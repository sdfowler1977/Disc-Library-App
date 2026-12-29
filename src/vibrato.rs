//! File delivery and the shared Operations contract for pitch modulation.
mod matroska;
mod movie;
mod wave;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::conversion_resources::{self, Job, Profile};
use crate::memory_budget::{self, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_vibrato::{Config, Vibrato, Waveform};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

type R<T> = Result<T, String>;

pub(crate) fn schema() -> Value {
    json!({
        "type":"object", "additionalProperties":false, "required":["source","output"],
        "properties":{
            "source":{"type":"string","minLength":1},
            "output":{"type":"string","minLength":1},
            "waveform":{"type":"string","enum":["sine","triangle","smoothed_square"]},
            "rate_hz":{"type":"number","exclusiveMinimum":0},
            "depth_cents":{"type":"number","minimum":0,"description":"Half the peak-to-peak pitch interval in cents"},
            "phase_deg":{"type":"number","description":"Initial modulation phase in degrees"},
            "fade_in_ms":{"type":"number","minimum":0},
            "stereo_offset_deg":{"type":"number","description":"Additional phase on right speakers in degrees"},
            "mix":{"type":"number","minimum":0,"maximum":1,"description":"Wet fraction, from 0 (dry) to 1 (wet)"},
            "square_smoothing":{"type":"number","exclusiveMinimum":0,"maximum":1,"description":"Fraction of the square cycle spent in transitions"},
            "track":{"type":"integer","minimum":0,"description":"One-based audio track in file order, or 0 for all"},
            "format":{"type":"string","enum":disc_library::audio_codecs::FORMAT_CHOICES},
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "buffer_frames":{"type":"integer","minimum":0,"description":"Frames per input buffer, or 0 for automatic"},
            "workers":{"type":"integer","minimum":0,"description":"CPU workers, or 0 for automatic"},
            "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
            "overwrite":{"type":"boolean","description":"Replace the destination only after successful rendering"}
        }
    })
}

pub(crate) fn arguments(args: &[String]) -> R<String> {
    if let [body] = args {
        if body.trim_start().starts_with('{') {
            return Ok(body.clone());
        }
    }
    let [source, output, options @ ..] = args else {
        return Err("Use --audio-vibrato SOURCE OUTPUT [OPTIONS] or a JSON object".into());
    };
    let schema = schema();
    let mut fields = json!({"source":source,"output":output});
    let mut iter = options.iter().peekable();
    while let Some(flag) = iter.next() {
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected an option, got {flag}"))?
            .replace('-', "_");
        if fields.get(&key).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
        let kind = schema["properties"][&key]["type"]
            .as_str()
            .ok_or_else(|| format!("Unknown option {flag}"))?;
        let value = if kind == "boolean" && iter.peek().is_none_or(|v| v.starts_with("--")) {
            Value::Bool(true)
        } else {
            let raw = iter
                .next()
                .ok_or_else(|| format!("Missing value for {flag}"))?;
            match kind {
                "string" => Value::String(raw.clone()),
                "number" => raw
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .map(Value::from)
                    .ok_or_else(|| format!("Invalid number for {flag}"))?,
                "integer" => Value::from(
                    raw.parse::<u64>()
                        .map_err(|_| format!("Invalid integer for {flag}"))?,
                ),
                _ => Value::from(
                    raw.parse::<bool>()
                        .map_err(|_| format!("Invalid boolean for {flag}"))?,
                ),
            }
        };
        fields[key] = value;
    }
    Ok(fields.to_string())
}

fn config(x: &Value) -> R<Config> {
    let mut c = Config::default();
    if let Some(waveform) = x.get("waveform") {
        c.waveform = match waveform.as_str() {
            Some("sine") => Waveform::Sine,
            Some("triangle") => Waveform::Triangle,
            Some("smoothed_square") => Waveform::SmoothedSquare,
            _ => return Err("Invalid vibrato waveform".into()),
        };
    }
    for (key, target) in [
        ("rate_hz", &mut c.rate_hz),
        ("depth_cents", &mut c.depth_cents),
        ("phase_deg", &mut c.phase_deg),
        ("fade_in_ms", &mut c.fade_in_ms),
        ("stereo_offset_deg", &mut c.stereo_offset_deg),
        ("mix", &mut c.mix),
        ("square_smoothing", &mut c.square_smoothing),
    ] {
        if let Some(value) = x.get(key) {
            *target = value.as_f64().ok_or_else(|| format!("Invalid {key}"))?;
        }
    }
    c.validate()?;
    Ok(c)
}

pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if values.get("overwrite").is_some_and(|v| v == true) {
        return Err("Specify overwrite for the individual output".into());
    }
    config(&Value::Object(values.clone())).map(|_| ())
}

fn count(x: &Value, key: &str) -> R<usize> {
    usize::try_from(x[key].as_u64().ok_or_else(|| format!("Invalid {key}"))?)
        .map_err(|_| format!("{key} exceeds the addressable range"))
}

struct Render<'a> {
    config: Config,
    track: usize,
    buffer_frames: usize,
    job: &'a Job,
    cancel: Option<&'a AtomicBool>,
}

impl Render<'_> {
    fn check(&self) -> R<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Acquire))
            || disc_os_ffi::fs::shutdown_requested()
        {
            return Err("Vibrato cancelled".into());
        }
        Ok(())
    }

    fn block(&self, channels: usize, frames: usize) -> usize {
        let size = if self.buffer_frames == 0 {
            (self.job.schedule.io_bytes / channels / size_of::<f64>())
                .max(self.job.schedule.workers)
        } else {
            self.buffer_frames
        };
        size.min(frames)
    }

    fn stream(
        &self,
        rate: u32,
        channels: usize,
        mask: Option<u32>,
        frames: usize,
        fixed: u64,
    ) -> R<Vibrato> {
        let stream = Vibrato::new(self.config, rate, channels, mask)?;
        let delay = stream.latency_frames().min(frames);
        let block = self.block(channels, frames);
        // The delay line holds two wings plus a push. Account for input,
        // worker stripes and the contiguous output, including the last drain.
        let samples = (delay as u64)
            .saturating_add(block as u64)
            .saturating_mul(channels as u64);
        self.job
            .ensure(fixed.saturating_add(samples.saturating_mul(8 * 8)))?;
        Ok(stream)
    }

    fn apply(&self, track: &mut Soundtrack, fixed: u64) -> R<usize> {
        let channels = track.channels;
        let frames = track.frames();
        if frames == 0 {
            return Err("Empty soundtrack".into());
        }
        let mut stream = self.stream(
            track.sample_rate,
            channels,
            track.channel_mask,
            frames,
            fixed,
        )?;
        let latency = stream.latency_frames();
        let block = self.block(channels, frames) * channels;
        let schedule = &self.job.schedule;
        let mut written = 0;
        let mut store = |track: &mut Soundtrack, samples: Vec<f64>| -> R<()> {
            let end = written + samples.len();
            if let Some(exact) = &mut track.source_f64_samples {
                exact[written..end].copy_from_slice(&samples);
            }
            for (target, sample) in track.samples[written..end].iter_mut().zip(samples) {
                *target = sample as f32;
                if !target.is_finite() {
                    return Err("Sample exceeds the delivery range".into());
                }
            }
            written = end;
            Ok(())
        };
        // The compensated output always trails the read head, so completed
        // frames can reuse the decoded track storage in place.
        for start in (0..track.samples.len()).step_by(block) {
            self.check()?;
            let end = (start + block).min(track.samples.len());
            let converted;
            let input = if let Some(exact) = &track.source_f64_samples {
                &exact[start..end]
            } else {
                converted = track.samples[start..end]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                &converted
            };
            store(track, stream.push(input, schedule, self.cancel)?)?;
        }
        store(track, stream.finish(schedule, self.cancel)?)?;
        if written != track.samples.len() {
            return Err("Incomplete vibrato soundtrack".into());
        }
        Ok(latency)
    }

    fn report(
        &self,
        number: usize,
        rate: u32,
        channels: usize,
        frames: usize,
        latency: usize,
    ) -> Value {
        json!({
            "track":number, "processed":self.track == 0 || self.track == number,
            "sample_rate":rate, "channels":channels, "frames":frames,
            "buffer_frames":self.block(channels, frames),
            "latency_frames":latency, "latency_ms":latency as f64 * 1000.0 / f64::from(rate),
        })
    }
}

// An exclusive, sibling directory lets the existing container writers create
// their own files while keeping the final name private until verification.
struct Stage(PathBuf);

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("Output directory: {e}"))?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".vibrato-{}-{n}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage the soundtrack: {e}")),
            }
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn path<'a>(x: &'a Value, key: &str) -> R<&'a Path> {
    let text = x[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Provide {key}"))?;
    let path = Path::new(text);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path)
}

pub(crate) fn operation(x: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let source = path(x, "source")?;
    let output = path(x, "output")?;
    let config = config(x)?;
    let format = AudioFormat::resolve_output(output, x["format"].as_str())?;
    let bitrate = u32::try_from(count(x, "bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?;
    let overwrite = x["overwrite"].as_bool().ok_or("Invalid overwrite")?;
    if !source.is_file() {
        return Err(format!("Missing source file {}", source.display()));
    }
    if let Ok(meta) = output.symlink_metadata() {
        if !overwrite || !meta.is_file() {
            return Err(format!(
                "Output {} already exists or is not a regular file",
                output.display()
            ));
        }
        if source.canonicalize().map_err(|e| e.to_string())?
            == output.canonicalize().map_err(|e| e.to_string())?
        {
            return Err("The output must be different from the source".into());
        }
    }
    let mut policy = memory_budget::shared_config();
    if x["resource_mode"] != "auto" {
        policy.mode = ResourceMode::parse_strict(x["resource_mode"].as_str().unwrap_or(""))
            .ok_or("Invalid resource_mode")?;
    }
    let requested = count(x, "workers")?;
    let mut profile = Profile::current(policy);
    if requested != 0 {
        profile.workers = requested;
    } else if policy.mode.is_yolo() {
        profile.workers = memory_budget::host_cpu_cores();
    }
    let (size, footprint) = conversion_resources::audio_footprint(source);
    let mut head = [0u8; 12];
    let mut reader = File::open(source).map_err(|e| format!("Cannot read source: {e}"))?;
    reader
        .read_exact(&mut head)
        .map_err(|e| format!("Truncated source: {e}"))?;
    let wave = format == AudioFormat::Wav
        && matches!(&head[..4], b"RIFF" | b"RF64")
        && &head[8..] == b"WAVE";
    let job = profile.admit(if wave { 0 } else { footprint }, usize::MAX, size)?;
    if requested != 0 && job.schedule.workers != requested {
        return Err(format!(
            "The memory budget cannot accommodate {requested} workers"
        ));
    }
    if requested != 0 {
        job.schedule.prepare_workers()?;
    }
    let render = Render {
        config,
        track: count(x, "track")?,
        buffer_frames: count(x, "buffer_frames")?,
        job: &job,
        cancel,
    };
    render.check()?;
    let stage = Stage::new(output)?;
    let staged = stage
        .0
        .join(output.file_name().ok_or("Missing output filename")?);
    let (reports, video) = job.schedule.run(|| -> R<_> {
        if wave {
            if render.track > 1 {
                return Err("Source has only one audio track".into());
            }
            format.validate_bitrate_kbps(bitrate, None, bitrate != 0)?;
            let report = wave::render(&render, reader, &staged, size, &head)?;
            return Ok((vec![report], false));
        }
        let iso = matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
        );
        let mkv = head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]);
        if matches!(format, AudioFormat::Mp4 | AudioFormat::Mov) && iso {
            return movie::render(&render, source, &staged, format, bitrate, footprint);
        }
        let (mut program, defaults) = if format == AudioFormat::Mkv && mkv {
            let (audio, defaults) =
                crate::legacy_footage::read_matroska_audio_tracks_in_order(source)?
                    .into_iter()
                    .unzip();
            (audio_io::MediaProgram::audio_only(audio), defaults)
        } else {
            audio_io::read_media_container_order(source)?
        };
        let mux = if format == AudioFormat::Mkv && (iso || mkv) {
            Some(matroska::Mux::read(source, &mut program, iso)?)
        } else {
            None
        };
        render.check()?;
        if render.track > program.audio.len() {
            return Err(format!("No audio track {} in source", render.track));
        }
        if !format.supports_video()
            && (program.has_video()
                || (iso
                    && crate::media_pipeline::mp4::read_tracks(source)?
                        .iter()
                        .any(|t| t.is_video()))
                || (mkv
                    && crate::media_pipeline::mkv::read_mkv_metadata(source)?
                        .tracks
                        .iter()
                        .any(|t| t.track_type == 1)))
        {
            return Err("Choose MP4, MOV or MKV to preserve the video".into());
        }
        let fixed = program.audio.iter().fold(footprint, |bytes, tr| {
            bytes.saturating_add((tr.samples.len() as u64).saturating_mul(24))
        });
        job.ensure(fixed)?;
        let mut reports = Vec::new();
        for (index, tr) in program.audio.iter_mut().enumerate() {
            format.validate_bitrate_kbps(bitrate, Some(tr.channels), bitrate != 0)?;
            let latency = if render.track == 0 || render.track == index + 1 {
                render.apply(tr, fixed)?
            } else {
                0
            };
            reports.push(render.report(
                index + 1,
                tr.sample_rate,
                tr.channels,
                tr.frames(),
                latency,
            ));
        }
        render.check()?;
        if let Some(mux) = mux {
            let video = mux.write(&staged, program.audio, &defaults, &render)?;
            audio_io::verify_output_file(&staged, format, video, reports.len())?;
            return Ok((reports, video));
        }
        let receipt = audio_io::write_media_preserving_order(
            &staged,
            &program,
            &defaults,
            x["format"].as_str(),
            bitrate,
        )?;
        Ok((reports, receipt.video_preserved))
    })?;
    let file = File::open(&staged).map_err(|e| e.to_string())?;
    file.sync_all()
        .map_err(|e| format!("Cannot sync output: {e}"))?;
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    drop(file);
    let mut response = x.clone();
    let latency = reports
        .iter()
        .filter(|r| r["processed"] == true)
        .max_by(|a, b| {
            a["latency_ms"]
                .as_f64()
                .unwrap()
                .total_cmp(&b["latency_ms"].as_f64().unwrap())
        })
        .ok_or("Missing processed audio track")?;
    response["latency_frames"] = latency["latency_frames"].clone();
    response["latency_ms"] = latency["latency_ms"].clone();
    response["latency_compensated"] = json!(true);
    response["audio_tracks"] = json!(reports.len());
    response["tracks"] = Value::Array(reports);
    response["format"] = json!(format.extension());
    response["video_preserved"] = json!(video);
    response["output_bytes"] = json!(bytes);
    response["resource_mode"] = json!(policy.mode.key());
    response["workers"] = json!(job.schedule.workers);
    response["workers_used"] = json!(job.schedule.observed_workers());
    render.check()?;
    if overwrite {
        fs::rename(&staged, output)
    } else {
        fs::hard_link(&staged, output)
    }
    .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
    Ok(response)
}
