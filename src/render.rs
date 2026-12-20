//! Product render operation backed by the durable media queue.

use crate::render_queue::{
    HandlerRegistry, JobContext, JobHandler, JobOutcome, JobState, RenderExecutor, RenderJob,
    RenderPolicy, RenderPreset, CHECKPOINT_FILE,
};
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

pub struct MediaRender;

/// The render that draws a compositor plan and writes the finished file.
pub struct CompositorRender;

impl JobHandler for CompositorRender {
    fn run(&self, job: &RenderJob, context: &JobContext) -> Result<JobOutcome, String> {
        context.check_cancelled()?;
        let output_path = context.output_path().to_path_buf();
        if output_path.exists() {
            return Err(format!(
                "render output already exists: {}",
                output_path.display()
            ));
        }
        let plan = job
            .preset
            .settings
            .get("plan")
            .ok_or("the compositor render carries no plan")?;
        let request: Value = serde_json::from_str(plan).map_err(|e| e.to_string())?;
        context.report_progress(0.1);
        context.check_cancelled()?;
        let report = crate::compositor::render_request(&request, &output_path)?;
        context.check_cancelled()?;
        if report.frames == 0 {
            return Err("the compositor wrote no pictures".into());
        }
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
        let manifest_path = crate::render_queue::manifest_path(&output_path);
        let manifest = crate::render_queue::manifest_text(job, &output_path, &output, frames);
        crate::render_queue::write_atomic(&manifest_path, &manifest)?;
        context.report_progress(1.0);
        Ok(JobOutcome {
            output: output_path,
            manifest: manifest_path,
            bytes: output.len() as u64,
        })
    }
}

impl JobHandler for MediaRender {
    fn run(&self, job: &RenderJob, context: &JobContext) -> Result<JobOutcome, String> {
        context.check_cancelled()?;
        let output_path = context.output_path().to_path_buf();
        if output_path.exists() {
            return Err(format!(
                "render output already exists: {}",
                output_path.display()
            ));
        }
        if job
            .source
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
        {
            let track = crate::audio_mastering::read_wave(&job.source)?;
            if track.frames() == 0 {
                return Err("source WAV has no audio frames".into());
            }
            context.report_progress(0.3);
            context.check_cancelled()?;
            let (mastered, _) = crate::audio_mastering::master(
                &track,
                &crate::audio_mastering::MasteringRequest::default(),
            )?;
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
            let manifest_path = crate::render_queue::manifest_path(&output_path);
            let manifest =
                crate::render_queue::manifest_text(job, &output_path, &output, verified.frames());
            crate::render_queue::write_atomic(&manifest_path, &manifest)?;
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
        let manifest_path = crate::render_queue::manifest_path(&output_path);
        let manifest = crate::render_queue::manifest_text(job, &output_path, &output, frames);
        crate::render_queue::write_atomic(&manifest_path, &manifest)?;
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
            source.with_extension("mp4")
        });
    let manifest = crate::render_queue::manifest_path(&output);
    let completed = job["state"] == "completed";
    let frames = if completed {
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
    };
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
        "manifest":completed.then_some(manifest),"bytes":completed.then(|| fs::metadata(&output).ok().map(|m|m.len())).flatten(),
        "frames":frames,"attempts":job["attempts"],"error":job["last_error"]}),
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
    } else {
        None
    };
    let frames = manifest
        .as_ref()
        .and_then(|x| fs::read_to_string(x).ok())
        .and_then(|x| serde_json::from_str::<Value>(&x).ok())
        .and_then(|x| {
            x["video_frames"]
                .as_u64()
                .or_else(|| x["audio_frames"].as_u64())
        });
    let bytes = outcome.as_ref().map(|x| x.bytes).or_else(|| {
        (job.state == JobState::Completed)
            .then(|| fs::metadata(job.output_path()).ok().map(|m| m.len()))
            .flatten()
    });
    Ok(
        json!({"id": id, "state": job.state.label(), "source": job.source,
        "output": job.output_path(), "manifest": manifest,
        "bytes": bytes, "frames": frames, "workers": pool.workers(), "progress": pool.progress(id),
        "attempts": job.attempts, "error": job.last_error}),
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
    registry.register("compositor", Arc::new(CompositorRender));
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
    let mut pool = RenderExecutor::open(path, policy, registry)?;
    match action {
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
            let audio = source
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("wav"));
            // The plan arrives as the text of a request: a string carries
            // its own text, and any other value is carried as its JSON.
            let plan = input.get("plan").map(|value| match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            });
            if audio {
                crate::audio_mastering::read_wave(&source)?;
            } else if plan.is_none() {
                crate::media_pipeline::source::detect(&source)?;
            }
            let expected = if audio { "wav" } else { "mp4" };
            if output
                .extension()
                .and_then(|x| x.to_str())
                .is_none_or(|x| !x.eq_ignore_ascii_case(expected))
            {
                return Err(format!("output must have a .{expected} extension"));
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
                if plan.is_some() {
                    "compositor"
                } else if audio {
                    "audio"
                } else {
                    "video"
                },
                format!(".{expected}"),
            );
            preset
                .settings
                .insert("output".into(), output.to_string_lossy().into_owned());
            preset.settings.insert("height".into(), height.to_string());
            preset
                .settings
                .insert("bitrate_kbps".into(), bitrate.to_string());
            if let Some(plan) = plan {
                preset.settings.insert("plan".into(), plan);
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
