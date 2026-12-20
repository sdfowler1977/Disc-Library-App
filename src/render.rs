//! Product render operation backed by the durable media queue.

use crate::render_queue::{
    HandlerRegistry, JobContext, JobHandler, JobOutcome, JobState, RenderExecutor, RenderJob,
    RenderPolicy, RenderPreset, SettleDetector, WatchPolicy, CHECKPOINT_FILE,
};
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

pub struct MediaRender;

fn read_audio(source: &Path) -> Result<crate::audio_mastering::Soundtrack, String> {
    if let Ok(tracks) = crate::media_pipeline::mp4::read_tracks(source) {
        let track = tracks
            .iter()
            .find(|track| &track.handler == b"soun")
            .ok_or("source has no audio track")?;
        let mut file = File::open(source).map_err(|e| e.to_string())?;
        if track.codec == "mp4a" {
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(crate::media_pipeline::mp4::read_sample(
                    &mut file, track, index,
                )?);
            }
            let pcm = crate::media_pipeline::decode_audio(&samples, usize::from(track.channels))?;
            return Ok(crate::audio_mastering::Soundtrack::new(
                track.sample_rate,
                usize::from(track.channels),
                pcm,
            ));
        }
        if track.is_ac3 {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(crate::media_pipeline::mp4::read_sample(
                    &mut file, track, index,
                )?);
            }
            let pcm = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
            let frames = pcm.planes.first().map_or(0, Vec::len);
            let mut samples = Vec::with_capacity(frames * pcm.channels);
            for index in 0..frames {
                for plane in &pcm.planes {
                    samples.push(f32::from(plane[index]) / 32768.0);
                }
            }
            return Ok(crate::audio_mastering::Soundtrack::new(
                pcm.sample_rate,
                pcm.channels,
                samples,
            ));
        }
        return Err(format!("audio codec {} is not decodable", track.codec));
    }
    crate::footage::read(source)?
        .audio
        .ok_or("source has no decodable audio track".into())
}

fn resize_clip(
    clip: &mut crate::footage::Clip,
    height: u32,
    context: &JobContext,
) -> Result<(), String> {
    if height == 0 || height as usize == clip.height {
        return Ok(());
    }
    let target_height = height as usize;
    if target_height < 16 || target_height % 2 != 0 || clip.height == 0 {
        return Err("render height must be even and at least 16".into());
    }
    let target_width = clip
        .width
        .checked_mul(target_height)
        .ok_or("render dimensions overflow")?
        / clip.height
        / 2
        * 2;
    if target_width < 16 {
        return Err("render width would be below 16".into());
    }
    let topology = crate::media_pipeline::compute::ComputeTopology::discover(
        crate::media_pipeline::types::MemoryPolicy::Standard,
        false,
    );
    let total = clip.frames.len();
    for (index, frame) in clip.frames.iter_mut().enumerate() {
        let (y, u, v) =
            crate::media_pipeline::color::rgb24_to_yuv420p(frame, clip.width, clip.height)?;
        let (y, u, v) = crate::media_pipeline::scale::rescale_yuv420p(
            &topology,
            crate::media_pipeline::scale::Resampler::Bicubic,
            &y,
            &u,
            &v,
            clip.width,
            clip.height,
            target_width,
            target_height,
        );
        *frame = crate::media_pipeline::color::yuv420p_to_rgb24(
            &y,
            &u,
            &v,
            target_width,
            target_height,
        )?;
        context.report_progress((index + 1) as f64 / total as f64 * 0.7);
        context.check_cancelled()?;
    }
    clip.width = target_width;
    clip.height = target_height;
    Ok(())
}

impl JobHandler for MediaRender {
    fn run(&self, job: &RenderJob, context: &JobContext) -> Result<JobOutcome, String> {
        context.check_cancelled()?;
        if !job.source.is_file() {
            return Err(format!(
                "render source is unavailable: {}",
                job.source.display()
            ));
        }
        let output_path = context.output_path().to_path_buf();
        if output_path.exists() {
            return Err(format!(
                "render output already exists: {}",
                output_path.display()
            ));
        }
        if let Some(steps) = job.preset.settings.get("steps") {
            let mut steps: Value = serde_json::from_str(steps).map_err(|e| e.to_string())?;
            let video_output = !output_path
                .extension()
                .is_some_and(|part| part.eq_ignore_ascii_case("wav"));
            let height = if video_output {
                job.preset
                    .settings
                    .get("height")
                    .map(|value| value.parse::<u32>())
                    .transpose()
                    .map_err(|e| e.to_string())?
                    .unwrap_or(0)
            } else {
                0
            };
            let bitrate = job
                .preset
                .settings
                .get("bitrate_kbps")
                .map(|value| value.parse::<u32>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(6000);
            if bitrate == 0 {
                return Err("bitrate_kbps must be positive".into());
            }
            if video_output {
                let operations = steps.as_array_mut().ok_or("steps must be an array")?;
                if let Some(target) = operations
                    .iter_mut()
                    .rev()
                    .find(|step| step["operation"] != "media_organizer")
                {
                    target
                        .as_object_mut()
                        .ok_or("studio step must be an object")?
                        .insert("bitrate_kbps".into(), json!(bitrate));
                }
            }
            let stage_holder = if height > 0 {
                Some(crate::unified_pipeline::Intermediate::new(&output_path)?)
            } else {
                None
            };
            let stage = if let Some(holder) = &stage_holder {
                let extension = output_path
                    .extension()
                    .and_then(|part| part.to_str())
                    .ok_or("output extension is required")?;
                holder.path(extension)
            } else {
                output_path.clone()
            };
            if stage.exists() {
                return Err("studio staging output already exists".into());
            }
            context.report_progress(0.05);
            crate::unified_pipeline::studio(&job.source, &stage, &steps)?;
            context.check_cancelled()?;
            if stage_holder.is_some() {
                let mut clip = crate::footage::read(&stage)?;
                if !clip.frames.is_empty() {
                    if clip.height == height as usize {
                        fs::rename(&stage, &output_path).map_err(|e| e.to_string())?;
                    } else {
                        resize_clip(&mut clip, height, context)?;
                        crate::footage::write(&output_path, &clip, bitrate)?;
                    }
                } else {
                    return Err(
                        "video height and bitrate do not apply to an audio-only output".into(),
                    );
                }
            }
            let output = fs::read(&output_path).map_err(|e| e.to_string())?;
            if output.is_empty() {
                return Err("studio output is empty".into());
            }
            let clip = crate::footage::read(&output_path)?;
            let frames = if clip.frames.is_empty() {
                clip.audio.as_ref().map_or(0, |track| track.frames())
            } else {
                clip.frames.len()
            };
            if frames == 0 {
                return Err("studio output has no decodable frames".into());
            }
            context.report_frames(frames);
            let manifest_path = crate::render_queue::manifest_path(&output_path);
            let manifest = crate::render_queue::manifest_text(job, &output_path, &output, frames);
            let _ = crate::render_queue::write_atomic(&manifest_path, &manifest);
            context.report_progress(1.0);
            return Ok(JobOutcome {
                output: output_path,
                manifest: manifest_path,
                bytes: output.len() as u64,
            });
        }
        let audio_output = output_path
            .extension()
            .is_some_and(|part| part.eq_ignore_ascii_case("wav"));
        let decoded_route = !audio_output
            && (output_path
                .extension()
                .is_some_and(|part| part.eq_ignore_ascii_case("mkv"))
                || matches!(
                    crate::media_pipeline::source::detect(&job.source)?,
                    crate::media_pipeline::source::SourceKind::Matroska
                        | crate::media_pipeline::source::SourceKind::Avi
                        | crate::media_pipeline::source::SourceKind::Asf
                        | crate::media_pipeline::source::SourceKind::Legacy(_)
                ));
        if decoded_route {
            let bitrate_kbps = job
                .preset
                .settings
                .get("bitrate_kbps")
                .map(|value| value.parse::<u32>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(6000);
            if bitrate_kbps == 0 {
                return Err("bitrate_kbps must be positive".into());
            }
            let height = job
                .preset
                .settings
                .get("height")
                .map(|value| value.parse::<u32>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(0);
            let mut clip = crate::footage::read(&job.source)?;
            resize_clip(&mut clip, height, context)?;
            context.report_progress(0.75);
            context.check_cancelled()?;
            crate::footage::write(&output_path, &clip, bitrate_kbps)?;
            let verified = crate::footage::read(&output_path)?;
            if verified.frames.is_empty() {
                return Err("rendered movie has no decodable pictures".into());
            }
            let output = fs::read(&output_path).map_err(|e| e.to_string())?;
            context.report_frames(verified.frames.len());
            let manifest_path = crate::render_queue::manifest_path(&output_path);
            let manifest = crate::render_queue::manifest_text(
                job,
                &output_path,
                &output,
                verified.frames.len(),
            );
            let _ = crate::render_queue::write_atomic(&manifest_path, &manifest);
            context.report_progress(1.0);
            return Ok(JobOutcome {
                output: output_path,
                manifest: manifest_path,
                bytes: output.len() as u64,
            });
        }
        if audio_output {
            let track = read_audio(&job.source)?;
            if track.frames() == 0 {
                return Err("source WAV has no audio frames".into());
            }
            context.report_progress(0.3);
            context.check_cancelled()?;
            let mastered = match crate::audio_mastering::master(
                &track,
                &crate::audio_mastering::MasteringRequest::default(),
            ) {
                Ok((mastered, _)) => mastered,
                Err(error) if error == "The soundtrack is too quiet to measure" => track,
                Err(error) => return Err(error),
            };
            crate::audio_mastering::write_wave(
                &output_path,
                &mastered,
                crate::audio_mastering::WaveFormat::Pcm24,
            )?;
            context.check_cancelled()?;
            let verified = crate::audio_mastering::read_wave(&output_path)?;
            if verified.frames() == 0 {
                return Err("rendered WAV has no audio frames".into());
            }
            let output = fs::read(&output_path).map_err(|e| e.to_string())?;
            context.report_frames(verified.frames());
            let manifest_path = crate::render_queue::manifest_path(&output_path);
            let manifest =
                crate::render_queue::manifest_text(job, &output_path, &output, verified.frames());
            let _ = crate::render_queue::write_atomic(&manifest_path, &manifest);
            context.report_progress(1.0);
            return Ok(JobOutcome {
                output: output_path,
                manifest: manifest_path,
                bytes: output.len() as u64,
            });
        }
        let height = job
            .preset
            .settings
            .get("height")
            .map(|x| x.parse::<u32>())
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or(0);
        let bitrate_kbps = job
            .preset
            .settings
            .get("bitrate_kbps")
            .map(|x| x.parse::<u32>())
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or(6000);
        if bitrate_kbps == 0 {
            return Err("bitrate_kbps must be positive".into());
        }
        let mut progress = |fraction: f32| {
            context.check_cancelled()?;
            context.report_progress(f64::from(fraction));
            Ok(())
        };
        let mut request = crate::media_pipeline::EncodeRequest {
            source: &job.source,
            output: &output_path,
            height,
            bitrate_kbps,
            tags: crate::media_pipeline::MediaTags::default(),
            chapters: Vec::new(),
            cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
            deinterlace: None,
            resampler: crate::media_pipeline::scale::Resampler::Bicubic,
            frame_rate: None,
            target: None,
            pad: None,
            detail: false,
            grain: None,
            audio_stream: None,
            audio_out: None,
            neural: None,
            progress: &mut progress,
        };
        crate::media_pipeline::transcode(&mut request)?;
        context.check_cancelled()?;
        let tracks = crate::media_pipeline::mp4::read_tracks(&output_path)?;
        let frames = tracks
            .iter()
            .find(|track| track.is_video() && track.codec == "avc1")
            .map(|track| track.sizes.len())
            .unwrap_or(0);
        if frames == 0 {
            return Err("rendered MP4 has no decodable video samples".into());
        }
        let output = fs::read(&output_path).map_err(|e| e.to_string())?;
        context.report_frames(frames);
        let manifest_path = crate::render_queue::manifest_path(&output_path);
        let manifest = crate::render_queue::manifest_text(job, &output_path, &output, frames);
        let _ = crate::render_queue::write_atomic(&manifest_path, &manifest);
        context.report_progress(1.0);
        Ok(JobOutcome {
            output: output_path,
            manifest: manifest_path,
            bytes: output.len() as u64,
        })
    }
}

fn number(input: &Value, key: &str, default: u64) -> Result<u64, String> {
    match input.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("{key} must be a nonnegative integer")),
    }
}

fn snapshot(path: &Path, id: u64) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let checkpoint: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let jobs = checkpoint["jobs"]
        .as_array()
        .ok_or("render queue is invalid")?;
    let count = |state: &str| jobs.iter().filter(|job| job["state"] == state).count();
    let queued = count("queued");
    let running = count("running");
    let waiting = count("waiting");
    let telemetry = &checkpoint["telemetry"];
    let span = telemetry["last_finished_ms"]
        .as_u64()
        .zip(telemetry["first_started_ms"].as_u64())
        .map(|(last, first)| last.saturating_sub(first))
        .filter(|span| *span > 0);
    let throughput = span.map(|span| {
        telemetry["completed"].as_u64().unwrap_or(0) as f64 * 3_600_000.0 / span as f64
    });
    let queue = json!({"queued": queued, "running": running, "waiting": waiting,
        "completed": count("completed"), "dead_lettered": count("dead-lettered"),
        "cancelled": count("cancelled"), "depth": queued + running + waiting,
        "throughput_per_hour": throughput, "eta_ms":null});
    let job = checkpoint["jobs"]
        .as_array()
        .ok_or("render queue is invalid")?
        .iter()
        .find(|job| job["id"].as_u64() == Some(id))
        .ok_or_else(|| format!("render job {id} was not found"))?;
    let output = job["preset"]["settings"]["output"]
        .as_str()
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let source = PathBuf::from(job["source"].as_str().unwrap_or_default());
            let stem = source
                .file_stem()
                .map(|part| part.to_string_lossy().into_owned())
                .unwrap_or_default();
            let suffix = job["preset"]["output_suffix"].as_str().unwrap_or_default();
            source.with_file_name(format!("{stem}{suffix}"))
        });
    let manifest = crate::render_queue::manifest_path(&output);
    let completed = job["state"] == "completed";
    let frames = job["frames"].as_u64().or_else(|| {
        if completed {
            fs::read_to_string(&manifest)
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| {
                    v["video_frames"]
                        .as_u64()
                        .or_else(|| v["audio_frames"].as_u64())
                })
        } else {
            None
        }
    });
    let state = if matches!(
        job["state"].as_str(),
        Some("running" | "queued" | "waiting")
    ) && crate::render_queue::cancel_path(path, id).exists()
    {
        "cancelling"
    } else {
        job["state"].as_str().unwrap_or("unknown")
    };
    Ok(
        json!({"id":id,"state":state,"source":job["source"],"output":output,
        "manifest":(completed && manifest.is_file()).then_some(manifest),"bytes":completed.then(|| fs::metadata(&output).ok().filter(|m|m.is_file()).map(|m|m.len())).flatten(),
        "frames":frames,"attempts":job["attempts"],"error":job["last_error"],
        "progress": job["progress"], "queue":queue}),
    )
}

fn state(pool: &RenderExecutor, id: u64) -> Result<Value, String> {
    let job = pool
        .get(id)
        .ok_or_else(|| format!("render job {id} was not found"))?;
    let outcome = pool.outcome(id);
    let manifest = if job.state == JobState::Completed {
        Some(
            outcome
                .as_ref()
                .map(|x| x.manifest.clone())
                .unwrap_or_else(|| crate::render_queue::manifest_path(&job.output_path())),
        )
        .filter(|path| path.is_file())
    } else {
        None
    };
    let frames = job.frames.or_else(|| {
        manifest
            .as_ref()
            .and_then(|x| fs::read_to_string(x).ok())
            .and_then(|x| serde_json::from_str::<Value>(&x).ok())
            .and_then(|x| {
                x["video_frames"]
                    .as_u64()
                    .or_else(|| x["audio_frames"].as_u64())
            })
    });
    let bytes = outcome.as_ref().map(|x| x.bytes).or_else(|| {
        (job.state == JobState::Completed)
            .then(|| {
                fs::metadata(job.output_path())
                    .ok()
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
            })
            .flatten()
    });
    Ok(
        json!({"id": id, "state": job.state.label(), "source": job.source,
        "output": job.output_path(), "manifest": manifest,
        "bytes": bytes, "frames": frames, "workers": pool.workers(),
        "progress": pool.progress(id).or_else(|| (job.state == JobState::Completed).then_some(1.0)),
        "attempts": job.attempts, "error": job.last_error,
        "queue": pool.telemetry()}),
    )
}

/// Submit, run, inspect or cancel a render. A missing action renders now.
pub fn operation(input: &Value) -> Result<Value, String> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("render");
    let workers = number(
        input,
        "workers",
        std::thread::available_parallelism()
            .map(|n| n.get() as u64)
            .unwrap_or(1),
    )?;
    let workers = usize::try_from(workers).map_err(|_| "workers exceeds platform range")?;
    if workers == 0 {
        return Err("workers must be positive".into());
    }
    let policy = RenderPolicy {
        concurrency: workers,
        max_attempts: u32::try_from(number(input, "max_attempts", 3)?)
            .map_err(|_| "invalid attempt count")?,
        base_delay: Duration::from_millis(number(input, "base_ms", 30_000)?),
        factor: u32::try_from(number(input, "factor", 2)?).map_err(|_| "invalid delay factor")?,
        max_delay: input
            .get("max_delay_ms")
            .map(|_| number(input, "max_delay_ms", 0).map(Duration::from_millis))
            .transpose()?,
    };
    let mut registry = HandlerRegistry::new();
    registry.register("video", Arc::new(MediaRender));
    registry.register("audio", Arc::new(MediaRender));
    let path = crate::queue::home().join(CHECKPOINT_FILE);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if action == "cancel" {
        let id = number(input, "id", 0)?;
        if id == 0 {
            return Err("id is required".into());
        }
        let job = snapshot(&path, id)?;
        if matches!(
            job["state"].as_str(),
            Some("completed" | "dead-lettered" | "cancelled")
        ) {
            return Err(format!("render job {id} is already terminal"));
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path.with_extension("lock"))
            .map_err(|e| e.to_string())?;
        if lock.try_lock().is_ok() {
            let mut queue = crate::render_queue::RenderQueue::open(&path, policy)?;
            queue.cancel(
                id,
                std::time::SystemTime::now(),
                "Cancelled by the consumer",
            )?;
            return snapshot(&path, id);
        }
        let marker = crate::render_queue::cancel_path(&path, id);
        File::create(&marker).map_err(|e| e.to_string())?;
        return Ok(json!({"id":id,"state":"cancelling"}));
    }
    if action == "status" {
        let id = number(input, "id", 0)?;
        if id == 0 {
            return Err("id is required".into());
        }
        return snapshot(&path, id);
    }
    if action == "list" {
        if !path.exists() {
            return Ok(
                json!({"jobs":[],"queue":{"queued":0,"running":0,"waiting":0,"completed":0,"dead_lettered":0,"cancelled":0,"depth":0,"throughput_per_hour":null}}),
            );
        }
        let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let checkpoint: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let jobs = checkpoint["jobs"]
            .as_array()
            .ok_or("render queue is invalid")?;
        let states = jobs
            .iter()
            .map(|job| {
                let id = job["id"].as_u64().ok_or("render job id is invalid")?;
                snapshot(&path, id)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let queue = states
            .first()
            .map(|state| state["queue"].clone())
            .unwrap_or(json!({
            "queued":0,"running":0,"waiting":0,"completed":0,"dead_lettered":0,
            "cancelled":0,"depth":0,"throughput_per_hour":null}));
        return Ok(json!({"jobs":states,"queue":queue}));
    }
    let lock_path = path.with_extension("lock");
    let _lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(lock_path)
        .map_err(|e| e.to_string())?;
    _lock
        .lock()
        .map_err(|e| format!("lock render queue: {e}"))?;
    let pool_path = path.clone();
    let mut pool = RenderExecutor::open(path, policy, registry)?;
    match action {
        "watch" => {
            let directory = input
                .get("directory")
                .and_then(Value::as_str)
                .ok_or("directory is required")?;
            let directory =
                fs::canonicalize(directory).map_err(|e| format!("watch directory: {e}"))?;
            if !directory.is_dir() {
                return Err("watch directory must be a folder".into());
            }
            let settle_ms = number(input, "settle_ms", 2000)?;
            let suffixes = match input.get("ignore_suffixes") {
                None => WatchPolicy::default().ignore_suffixes,
                Some(value) => value
                    .as_array()
                    .ok_or("ignore_suffixes must be an array")?
                    .iter()
                    .map(|item| {
                        item.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| "ignore suffix must be text".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            };
            let presets = input
                .get("presets")
                .and_then(Value::as_array)
                .ok_or("presets array is required")?;
            if presets.is_empty() {
                return Err("presets must contain an output profile".into());
            }
            let mut profiles = Vec::with_capacity(presets.len());
            for value in presets {
                let name = value
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("preset name is required")?;
                let suffix = value
                    .get("output_suffix")
                    .and_then(Value::as_str)
                    .ok_or("preset output_suffix is required")?;
                if name.is_empty() || suffix.is_empty() {
                    return Err("preset name and suffix must not be empty".into());
                }
                if !((name == "video" && (suffix.ends_with(".mp4") || suffix.ends_with(".mkv")))
                    || (name == "audio" && suffix.ends_with(".wav")))
                {
                    return Err(
                        "watch preset must name a supported render handler and output suffix"
                            .into(),
                    );
                }
                let mut preset = RenderPreset::new(name, suffix);
                if name == "video" {
                    for (key, fallback) in [("height", 0), ("bitrate_kbps", 6000)] {
                        let value = number(input, key, fallback)?;
                        preset.settings.insert(key.into(), value.to_string());
                    }
                }
                if let Some(settings) = value.get("settings") {
                    for (key, value) in settings
                        .as_object()
                        .ok_or("preset settings must be an object")?
                    {
                        preset.settings.insert(
                            key.clone(),
                            value
                                .as_str()
                                .ok_or("preset settings values must be text")?
                                .to_owned(),
                        );
                    }
                }
                if name == "video" {
                    for key in ["height", "bitrate_kbps"] {
                        let number = preset.settings[key].parse::<u32>()
                            .map_err(|_| format!("Invalid watch preset {key}"))?;
                        if key == "bitrate_kbps" && number == 0 {
                            return Err("bitrate_kbps must be positive".into());
                        }
                    }
                }
                if let Some(steps) = value.get("steps").or_else(|| input.get("steps")) {
                    if !crate::planner::media_steps(steps)?.is_empty() {
                        preset.settings.insert("steps".into(), steps.to_string());
                    }
                }
                profiles.push(preset);
            }
            let priority =
                i32::try_from(input.get("priority").and_then(Value::as_i64).unwrap_or(0))
                    .map_err(|_| "priority exceeds range")?;
            let mut detector = SettleDetector::new(WatchPolicy {
                settle_window: Duration::from_millis(settle_ms),
                ignore_suffixes: suffixes,
            });
            detector.scan(&directory, std::time::SystemTime::now())?;
            if settle_ms > 0 {
                std::thread::sleep(Duration::from_millis(settle_ms));
            }
            let scan = detector.scan(&directory, std::time::SystemTime::now())?;
            let mut ids = Vec::new();
            let mut source_errors = Vec::new();
            let owned_outputs: Vec<PathBuf> = pool
                .jobs()
                .into_iter()
                .map(|job| job.output_path())
                .collect();
            for source in &scan.settled {
                if source == pool_path.as_path()
                    || owned_outputs.contains(source)
                    || source
                        .extension()
                        .and_then(|part| part.to_str())
                        .is_some_and(|part| matches!(part, "json" | "lock" | "manifest"))
                {
                    continue;
                }
                let (video_available, audio_available) = match crate::footage::read(source) {
                    Ok(clip) => (!clip.frames.is_empty(), clip.audio.is_some()),
                    Err(video_error) => match read_audio(source) {
                        Ok(_) => (false, true),
                        Err(audio_error) => {
                            source_errors.push(json!({"source":source,
                                "error":format!("{video_error}; audio: {audio_error}")}));
                            continue;
                        }
                    },
                };
                let selected: Vec<RenderPreset> = profiles
                    .iter()
                    .filter(|preset| {
                        (preset.name == "audio" && audio_available)
                            || (preset.name == "video" && video_available)
                    })
                    .cloned()
                    .collect();
                if selected.is_empty() {
                    continue;
                }
                match pool.ingest_settled(std::slice::from_ref(source), &selected, priority) {
                    Ok(added) => ids.extend(added),
                    Err(error) => source_errors.push(json!({"source":source,"error":error})),
                }
            }
            Ok(json!({"settled": scan.settled, "growing": scan.growing,
                "ignored": scan.ignored, "source_errors":source_errors,
                "ids": ids, "queue": pool.telemetry()}))
        }
        "render" | "submit" => {
            let source = input
                .get("source")
                .and_then(Value::as_str)
                .ok_or("source is required")?;
            let output = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("output is required")?;
            let output = if Path::new(output).is_absolute() {
                PathBuf::from(output)
            } else {
                std::env::current_dir()
                    .map_err(|e| e.to_string())?
                    .join(output)
            };
            if output.exists() {
                return Err("render output already exists".into());
            }
            let source = fs::canonicalize(source).map_err(|e| format!("source: {e}"))?;
            if source == output {
                return Err("source and output must differ".into());
            }
            if pool.pending().iter().any(|job| job.output_path() == output) {
                return Err("an unfinished render already owns this output".into());
            }
            let audio = output
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("wav"));
            if audio {
                read_audio(&source)?;
            } else if crate::footage::read(&source)?.frames.is_empty() {
                return Err("source has no decodable pictures".into());
            }
            let expected = if audio { "wav" } else { "mp4" };
            if output.extension().and_then(|x| x.to_str()).is_none_or(|x| {
                !x.eq_ignore_ascii_case(expected) && !(!audio && x.eq_ignore_ascii_case("mkv"))
            }) {
                return Err(format!(
                    "output must have a .{expected}{} extension",
                    if audio { "" } else { " or .mkv" }
                ));
            }
            let height = number(input, "height", 0)?;
            let bitrate = number(input, "bitrate_kbps", 6000)?;
            if bitrate == 0 || bitrate > u32::MAX as u64 || height > u32::MAX as u64 {
                return Err("invalid render settings".into());
            }
            if let Some(parent) = output.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut preset = RenderPreset::new(
                if audio { "audio" } else { "video" },
                format!(".{expected}"),
            );
            preset
                .settings
                .insert("output".into(), output.to_string_lossy().into_owned());
            preset.settings.insert("height".into(), height.to_string());
            preset
                .settings
                .insert("bitrate_kbps".into(), bitrate.to_string());
            if let Some(steps) = input.get("steps") {
                if !crate::planner::media_steps(steps)?.is_empty() {
                    preset.settings.insert("steps".into(), steps.to_string());
                }
            }
            let id = pool.enqueue(&source, preset, 0)?;
            if action == "submit" {
                return state(&pool, id);
            }
            pool.start()?;
            pool.dispatch()?;
            while !pool.wait_idle(Duration::from_secs(60)) {}
            let result = state(&pool, id)?;
            if pool.get(id).is_some_and(|j| j.state == JobState::Completed) {
                Ok(result)
            } else {
                Err(result["error"]
                    .as_str()
                    .unwrap_or("render did not complete")
                    .to_owned())
            }
        }
        "run" => {
            let ids: Vec<u64> = pool.pending().iter().map(|job| job.id).collect();
            pool.start()?;
            pool.dispatch()?;
            while !pool.wait_idle(Duration::from_secs(60)) {}
            let jobs = ids
                .iter()
                .map(|id| state(&pool, *id))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(job) = jobs.iter().find(|job| job["state"] == "dead-lettered") {
                return Err(format!("render job {} failed: {}", job["id"], job["error"]));
            }
            Ok(json!({"jobs": jobs}))
        }
        _ => Err(format!("unknown render action {action}")),
    }
}
