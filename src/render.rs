//! Product render operation backed by the durable parallel media queue.

use crate::render_containers::OutputContainer;
use crate::render_queue::{
    HandlerRegistry, JobContext, JobHandler, JobOutcome, JobState, RenderExecutor, RenderJob,
    RenderPolicy, RenderPreset, SettleDetector, WatchPolicy, CHECKPOINT_FILE,
};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub struct MediaRender;

fn read_audio(source: &Path) -> Result<crate::audio_mastering::Soundtrack, String> {
    let mut magic = [0u8; 4];
    if let Ok(mut file) = File::open(source) {
        if file.read_exact(&mut magic).is_ok() && &magic == b"fLaC" {
            return crate::render_containers::read_flac(source);
        }
    }
    if let Ok(tracks) = crate::media_pipeline::mp4::read_tracks(source) {
        let sound = tracks.iter().filter(|track| &track.handler == b"soun");
        let track = sound
            .clone()
            .find(|track| track.enabled && track.language == *b"eng")
            .or_else(|| sound.clone().find(|track| track.language == *b"eng"))
            .or_else(|| sound.clone().find(|track| track.enabled))
            .or_else(|| sound.into_iter().next())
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
            let mut sound = crate::audio_mastering::Soundtrack::new(
                track.sample_rate,
                usize::from(track.channels),
                pcm,
            );
            sound.language = track.language;
            sound.name = track.name.clone();
            return Ok(sound);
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
            let mut sound =
                crate::audio_mastering::Soundtrack::new(pcm.sample_rate, pcm.channels, samples);
            sound.language = track.language;
            sound.name = track.name.clone();
            return Ok(sound);
        }
        return Err(format!("audio codec {} is not decodable", track.codec));
    }
    crate::footage::read(source)?
        .audio
        .into_iter()
        .next()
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

fn finish_output(
    job: &RenderJob,
    context: &JobContext,
    output_path: &Path,
    frames: usize,
) -> Result<JobOutcome, String> {
    let output = fs::read(output_path).map_err(|e| e.to_string())?;
    if output.is_empty() {
        return Err("render output is empty".into());
    }
    if frames == 0 {
        return Err("render output has no decodable frames".into());
    }
    context.report_frames(frames);
    let manifest_path = crate::render_queue::manifest_path(output_path);
    let manifest = crate::render_queue::manifest_text(job, output_path, &output, frames);
    let _ = crate::render_queue::write_atomic(&manifest_path, &manifest);
    context.report_progress(1.0);
    Ok(JobOutcome {
        output: output_path.to_path_buf(),
        manifest: manifest_path,
        bytes: output.len() as u64,
    })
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
        let container = OutputContainer::resolve(
            &output_path,
            job.preset.settings.get("container").map(String::as_str),
        )?;
        let height = if container.is_audio_only() {
            0
        } else {
            job.preset
                .settings
                .get("height")
                .map(|value| value.parse::<u32>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(0)
        };
        let bitrate_kbps = job
            .preset
            .settings
            .get("bitrate_kbps")
            .map(|value| value.parse::<u32>())
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or(6000);
        if !container.is_audio_only() && bitrate_kbps == 0 {
            return Err("bitrate_kbps must be positive".into());
        }

        // Delivery-profile route through unified_pipeline::run (with optional
        // studio steps pre-stage and unified-union container finalization).
        if let Some(profile_id) = job
            .preset
            .settings
            .get("profile")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            if container.is_audio_only() {
                return Err("delivery profile requires a video output container".into());
            }
            let profile = crate::delivery_profiles::PlaybackProfile::from_id(profile_id)
                .ok_or_else(|| format!("unknown delivery profile {profile_id:?}"))?;
            let _edited_holder;
            let source_for_pipeline = if let Some(steps_text) = job.preset.settings.get("steps") {
                let steps: Value =
                    serde_json::from_str(steps_text).map_err(|e| e.to_string())?;
                let holder = crate::unified_pipeline::Intermediate::new(&output_path)?;
                let staged = holder.path("mp4");
                crate::unified_pipeline::studio(&job.source, &staged, &steps)?;
                context.check_cancelled()?;
                _edited_holder = Some(holder);
                staged
            } else {
                _edited_holder = None;
                job.source.clone()
            };
            let _pipeline_holder;
            let pipeline_output = if container == OutputContainer::Mp4 {
                _pipeline_holder = None;
                output_path.clone()
            } else {
                let holder = crate::unified_pipeline::Intermediate::new(&output_path)?;
                let staged = holder.path("mp4");
                _pipeline_holder = Some(holder);
                staged
            };
            let mut request =
                crate::unified_pipeline::Request::new(&source_for_pipeline, &pipeline_output, profile);
            if crate::media_pipeline::mp4::read_tracks(&source_for_pipeline)
                .is_ok_and(|tracks| tracks.iter().any(|t| t.handler == *b"soun"))
            {
                request.soundtrack = crate::unified_pipeline::SoundtrackSource::FromSource;
            }
            let report = crate::unified_pipeline::run(
                &request,
                &mut |progress: &crate::unified_pipeline::Progress| {
                if progress.total > 0 {
                    let frac = (progress.done as f64 / progress.total as f64).clamp(0.0, 0.85);
                    context.report_progress(frac);
                }
            })?;
            context.check_cancelled()?;
            let frames = if container == OutputContainer::Mp4 {
                report.pictures as usize
            } else {
                let clip = crate::footage::read(&pipeline_output)?;
                crate::render_containers::write_video_container(
                    &output_path,
                    container,
                    &clip,
                    bitrate_kbps,
                )?
            };
            return finish_output(job, context, &output_path, frames);
        }

        // Studio steps route through unified_pipeline::studio.
        if let Some(steps) = job.preset.settings.get("steps") {
            let mut steps: Value = serde_json::from_str(steps).map_err(|e| e.to_string())?;
            if !container.is_audio_only() {
                let operations = steps.as_array_mut().ok_or("steps must be an array")?;
                if let Some(target) = operations
                    .iter_mut()
                    .rev()
                    .find(|step| step["operation"] != "media_organizer")
                {
                    target
                        .as_object_mut()
                        .ok_or("studio step must be an object")?
                        .insert("bitrate_kbps".into(), json!(bitrate_kbps));
                }
            }
            let needs_stage = if container.is_audio_only() {
                container != OutputContainer::Wav
            } else {
                height > 0 || container != OutputContainer::Mp4
            };
            let stage_holder = if needs_stage {
                Some(crate::unified_pipeline::Intermediate::new(&output_path)?)
            } else {
                None
            };
            let stage = if let Some(holder) = &stage_holder {
                holder.path(if container.is_audio_only() { "wav" } else { "mp4" })
            } else {
                output_path.clone()
            };
            if stage.exists() {
                return Err("studio staging output already exists".into());
            }
            context.report_progress(0.05);
            crate::unified_pipeline::studio(&job.source, &stage, &steps)?;
            context.check_cancelled()?;
            let frames = if container.is_audio_only() {
                if stage_holder.is_some() {
                    let track = crate::audio_mastering::read_wave(&stage)?;
                    crate::render_containers::write_audio_container(&output_path, container, &track)?
                } else {
                    let clip = crate::footage::read(&output_path)?;
                    clip.audio.first().map_or(0, |track| track.frames())
                }
            } else if stage_holder.is_some() {
                let mut clip = crate::footage::read(&stage)?;
                if clip.frames.is_empty() {
                    return Err(
                        "video height and bitrate do not apply to an audio-only output".into(),
                    );
                }
                if height > 0 && clip.height != height as usize {
                    resize_clip(&mut clip, height, context)?;
                }
                if container == OutputContainer::Mp4 && (height == 0 || clip.height == height as usize) {
                    if height == 0 {
                        fs::rename(&stage, &output_path).map_err(|e| e.to_string())?;
                        clip.frames.len()
                    } else {
                        crate::render_containers::write_video_container(
                            &output_path,
                            container,
                            &clip,
                            bitrate_kbps,
                        )?
                    }
                } else {
                    crate::render_containers::write_video_container(
                        &output_path,
                        container,
                        &clip,
                        bitrate_kbps,
                    )?
                }
            } else {
                let clip = crate::footage::read(&output_path)?;
                if clip.frames.is_empty() {
                    clip.audio.first().map_or(0, |track| track.frames())
                } else {
                    clip.frames.len()
                }
            };
            return finish_output(job, context, &output_path, frames);
        }

        // Audio-only container route (WAV / FLAC).
        if container.is_audio_only() {
            let track = read_audio(&job.source)?;
            if track.frames() == 0 {
                return Err("source audio has no frames".into());
            }
            context.report_progress(0.3);
            context.check_cancelled()?;
            let mut mastered = match crate::audio_mastering::master(
                &track,
                &crate::audio_mastering::MasteringRequest::default(),
            ) {
                Ok((mastered, _)) => mastered,
                Err(error) if error == "The soundtrack is too quiet to measure" => track.clone(),
                Err(error) => return Err(error),
            };
            mastered.language = track.language;
            mastered.name = track.name.clone();
            let frames =
                crate::render_containers::write_audio_container(&output_path, container, &mastered)?;
            context.check_cancelled()?;
            return finish_output(job, context, &output_path, frames);
        }

        // Decoded video route (supports every unified-union video container).
        if let Ok(mut clip) = crate::footage::read(&job.source) {
            if !clip.frames.is_empty() {
                resize_clip(&mut clip, height, context)?;
                context.report_progress(0.75);
                context.check_cancelled()?;
                let frames = crate::render_containers::write_video_container(
                    &output_path,
                    container,
                    &clip,
                    bitrate_kbps,
                )?;
                return finish_output(job, context, &output_path, frames);
            }
        }

        // Direct transcode fallback (for streams handled directly by media_pipeline::transcode).
        let _transcode_holder;
        let transcode_target = if container == OutputContainer::Mp4 {
            _transcode_holder = None;
            output_path.clone()
        } else {
            let holder = crate::unified_pipeline::Intermediate::new(&output_path)?;
            let staged = holder.path("mp4");
            _transcode_holder = Some(holder);
            staged
        };
        let mut progress = |fraction: f32| {
            context.check_cancelled()?;
            context.report_progress(f64::from(fraction) * 0.85);
            Ok(())
        };
        let mut request = crate::media_pipeline::EncodeRequest {
            source: &job.source,
            output: &transcode_target,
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
        let frames = if container == OutputContainer::Mp4 {
            let tracks = crate::media_pipeline::mp4::read_tracks(&output_path)?;
            let frames = tracks
                .iter()
                .find(|track| track.is_video() && track.codec == "avc1")
                .map(|track| track.sizes.len())
                .unwrap_or(0);
            if frames == 0 {
                return Err("rendered MP4 has no decodable video samples".into());
            }
            frames
        } else {
            let clip = crate::footage::read(&transcode_target)?;
            crate::render_containers::write_video_container(
                &output_path,
                container,
                &clip,
                bitrate_kbps,
            )?
        };
        finish_output(job, context, &output_path, frames)
    }
}

fn number(input: &Value, key: &str, default: u64) -> Result<u64, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("{key} must be a nonnegative integer")),
    }
}

fn default_workers() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

fn parse_policy(input: &Value) -> Result<RenderPolicy, String> {
    let workers = usize::try_from(number(input, "workers", default_workers())?)
        .map_err(|_| "workers exceeds platform range")?;
    if workers == 0 {
        return Err("workers must be positive".into());
    }
    let max_attempts = u32::try_from(number(input, "max_attempts", 3)?)
        .map_err(|_| "invalid attempt count")?;
    let base_delay = Duration::from_millis(number(input, "base_ms", 30_000)?);
    let factor = u32::try_from(number(input, "factor", 2)?).map_err(|_| "invalid delay factor")?;
    let max_delay_raw = number(input, "max_delay_ms", 0)?;
    let max_delay = if max_delay_raw == 0 {
        None
    } else {
        Some(Duration::from_millis(max_delay_raw))
    };
    let policy = RenderPolicy {
        concurrency: workers,
        max_attempts,
        base_delay,
        factor,
        max_delay,
    };
    policy.validate()?;
    Ok(policy)
}

fn policy_json(policy: &RenderPolicy) -> Value {
    json!({
        "concurrency": policy.concurrency,
        "max_attempts": policy.max_attempts,
        "base_ms": policy.base_delay.as_millis() as u64,
        "factor": policy.factor,
        "max_delay_ms": policy.max_delay.map(|d| d.as_millis() as u64),
    })
}

fn media_registry() -> HandlerRegistry {
    let mut registry = HandlerRegistry::new();
    let handler: Arc<dyn JobHandler> = Arc::new(MediaRender);
    registry.register("video", Arc::clone(&handler));
    registry.register("audio", Arc::clone(&handler));
    registry.set_default(handler);
    registry
}

fn checkpoint_path() -> Result<PathBuf, String> {
    let path = crate::queue::home().join(CHECKPOINT_FILE);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    Ok(path)
}

struct RenderService {
    pool: RenderExecutor,
    _lock: File,
    checkpoint: PathBuf,
}

static RENDER_SERVICE: OnceLock<Mutex<Option<RenderService>>> = OnceLock::new();

fn render_service() -> &'static Mutex<Option<RenderService>> {
    RENDER_SERVICE.get_or_init(|| Mutex::new(None))
}

struct WatchService {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Value>>,
    thread: JoinHandle<()>,
}

static WATCH_SERVICE: OnceLock<Mutex<Option<WatchService>>> = OnceLock::new();
static WATCH_STOP: AtomicBool = AtomicBool::new(false);
thread_local! { static LIVE_DETECTOR: RefCell<Option<SettleDetector>> = const { RefCell::new(None) }; }

fn service() -> &'static Mutex<Option<WatchService>> {
    WATCH_SERVICE.get_or_init(|| Mutex::new(None))
}

fn live_queue_telemetry(path: &Path, fallback_workers: usize) -> Option<Value> {
    let guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(svc) = guard.as_ref().filter(|s| s.checkpoint == path && s.pool.is_running()) {
        return Some(svc.pool.telemetry());
    }
    drop(guard);
    queue_summary(path, fallback_workers).ok()
}

fn watch_status_with_queue(precomputed_queue: Option<Value>) -> Value {
    let snapshot_status = {
        let guard = service().lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|svc| {
            let mut status = svc
                .status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            status["enabled"] = json!(!svc.thread.is_finished());
            status
        })
    };
    match snapshot_status {
        Some(mut status) => {
            if let Some(queue) = precomputed_queue {
                status["queue"] = queue;
            } else {
                let workers = status["workers"].as_u64().unwrap_or(1).max(1) as usize;
                if let Some(queue) =
                    live_queue_telemetry(&crate::queue::home().join(CHECKPOINT_FILE), workers)
                {
                    status["queue"] = queue;
                }
            }
            status
        }
        None => json!({"enabled":false,"ids":[],"source_errors":[],"queue":null}),
    }
}

fn watch_status() -> Value {
    watch_status_with_queue(None)
}

fn queue_summary(path: &Path, slots: usize) -> Result<Value, String> {
    let checkpoint: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    queue_summary_value(&checkpoint, slots)
}

fn queue_summary_value(checkpoint: &Value, slots: usize) -> Result<Value, String> {
    let jobs = checkpoint["jobs"]
        .as_array()
        .ok_or("render queue is invalid")?;
    let count = |state: &str| jobs.iter().filter(|job| job["state"] == state).count();
    let depth = count("queued") + count("running") + count("waiting");
    let telemetry = &checkpoint["telemetry"];
    let average = telemetry["duration_ema_ms"]
        .as_f64()
        .filter(|x| telemetry["completed"].as_u64().unwrap_or(0) > 0 && x.is_finite() && *x >= 0.0);
    let eta = average.filter(|_| depth > 0).map(|mean| {
        let waves = depth.div_ceil(slots.max(1)) as f64;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let retry = jobs
            .iter()
            .filter(|job| job["state"] == "waiting")
            .filter_map(|job| job["retry_after_ms"].as_u64())
            .map(|deadline| deadline.saturating_sub(now) as f64 + mean)
            .fold(0.0_f64, f64::max);
        (waves * mean).max(retry).min(u64::MAX as f64) as u64
    });
    let span = telemetry["last_finished_ms"]
        .as_u64()
        .zip(telemetry["first_started_ms"].as_u64())
        .map(|(end, start)| end.saturating_sub(start))
        .filter(|span| *span > 0);
    let throughput = span.map(|span| {
        telemetry["completed"].as_u64().unwrap_or(0) as f64 * 3_600_000.0 / span as f64
    });
    Ok(json!({
        "queued": count("queued"),
        "running": count("running"),
        "waiting": count("waiting"),
        "completed": count("completed"),
        "dead_lettered": count("dead-lettered"),
        "cancelled": count("cancelled"),
        "depth": depth,
        "throughput_per_hour": throughput,
        "eta_ms": eta
    }))
}

fn empty_queue_summary() -> Value {
    json!({
        "queued": 0,
        "running": 0,
        "waiting": 0,
        "completed": 0,
        "dead_lettered": 0,
        "cancelled": 0,
        "depth": 0,
        "throughput_per_hour": null,
        "eta_ms": null
    })
}

fn parse_watch_presets(input: &Value) -> Result<Vec<(RenderPreset, OutputContainer)>, String> {
    let presets = input
        .get("presets")
        .and_then(Value::as_array)
        .ok_or("presets array is required")?;
    if presets.is_empty() {
        return Err("presets must contain an output profile".into());
    }
    let mut outputs = std::collections::BTreeSet::new();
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
        let container = OutputContainer::validate_preset_suffix(name, suffix)?;
        if !outputs.insert(suffix.to_owned()) {
            return Err("watch presets share an output suffix".into());
        }
        let mut preset = RenderPreset::new(name, suffix);
        preset
            .settings
            .insert("container".into(), container.label().into());
        if !container.is_audio_only() {
            for (key, fallback) in [("height", 0), ("bitrate_kbps", 6000)] {
                let val = number(input, key, fallback)?;
                preset.settings.insert(key.into(), val.to_string());
            }
            if let Some(profile) = input
                .get("profile")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if crate::delivery_profiles::PlaybackProfile::from_id(profile).is_none() {
                    return Err(format!("unknown delivery profile {profile:?}"));
                }
                preset.settings.insert("profile".into(), profile.to_owned());
            }
        }
        if let Some(settings) = value.get("settings") {
            for (key, val) in settings
                .as_object()
                .ok_or("preset settings must be an object")?
            {
                let text = val
                    .as_str()
                    .ok_or("preset settings values must be text")?
                    .to_owned();
                if key == "container" && !text.trim().is_empty() {
                    let parsed = OutputContainer::parse(&text)
                        .ok_or_else(|| format!("unsupported output container {text:?}"))?;
                    if parsed != container
                        && !(parsed == OutputContainer::HybridMp4
                            && container == OutputContainer::Mp4)
                    {
                        return Err(format!(
                            "preset container {text:?} does not match suffix {suffix:?}"
                        ));
                    }
                }
                if key == "profile"
                    && !text.trim().is_empty()
                    && crate::delivery_profiles::PlaybackProfile::from_id(text.trim()).is_none()
                {
                    return Err(format!("unknown delivery profile {text:?}"));
                }
                preset.settings.insert(key.clone(), text);
            }
        }
        if !container.is_audio_only() {
            for key in ["height", "bitrate_kbps"] {
                let parsed = preset
                    .settings
                    .get(key)
                    .map(|s| s.parse::<u32>())
                    .transpose()
                    .map_err(|_| format!("Invalid watch preset {key}"))?
                    .unwrap_or(if key == "height" { 0 } else { 6000 });
                if key == "bitrate_kbps" && parsed == 0 {
                    return Err("bitrate_kbps must be positive".into());
                }
            }
        }
        if let Some(steps) = value.get("steps").or_else(|| input.get("steps")) {
            if !crate::planner::media_steps(steps)?.is_empty() {
                preset.settings.insert("steps".into(), steps.to_string());
            }
        }
        let resolved_container = preset
            .settings
            .get("container")
            .and_then(|c| OutputContainer::parse(c))
            .unwrap_or(container);
        profiles.push((preset, resolved_container));
    }
    Ok(profiles)
}

fn build_single_preset(
    source: &Path,
    output: &Path,
    input: &Value,
) -> Result<(RenderPreset, OutputContainer), String> {
    let explicit_container = input
        .get("container")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let container = OutputContainer::resolve(output, explicit_container)?;
    if container.is_audio_only() {
        read_audio(source)?;
    } else if crate::footage::read(source)?.frames.is_empty() {
        return Err("source has no decodable pictures".into());
    }
    let height = number(input, "height", 0)?;
    let bitrate = number(input, "bitrate_kbps", 6000)?;
    if bitrate == 0 || bitrate > u32::MAX as u64 || height > u32::MAX as u64 {
        return Err("invalid render settings".into());
    }
    let profile = input
        .get("profile")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(profile_id) = profile {
        if container.is_audio_only() {
            return Err("delivery profile requires a video output container".into());
        }
        if crate::delivery_profiles::PlaybackProfile::from_id(profile_id).is_none() {
            return Err(format!("unknown delivery profile {profile_id:?}"));
        }
    }
    let preset_name = input
        .get("preset")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if container.is_audio_only() {
            "audio"
        } else {
            "video"
        });
    let suffix = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_else(|| container.default_suffix().to_owned());
    let mut preset = RenderPreset::new(preset_name, suffix);
    preset
        .settings
        .insert("output".into(), output.to_string_lossy().into_owned());
    preset
        .settings
        .insert("container".into(), container.label().into());
    preset.settings.insert("height".into(), height.to_string());
    preset
        .settings
        .insert("bitrate_kbps".into(), bitrate.to_string());
    if let Some(profile_id) = profile {
        preset
            .settings
            .insert("profile".into(), profile_id.to_owned());
    }
    if let Some(steps) = input.get("steps") {
        if !crate::planner::media_steps(steps)?.is_empty() {
            preset.settings.insert("steps".into(), steps.to_string());
        }
    }
    Ok((preset, container))
}

fn parse_priority(input: &Value) -> Result<i32, String> {
    match input.get("priority") {
        None | Some(Value::Null) => Ok(0),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| "priority exceeds range".into()),
    }
}

/// Start the managed background parallel worker pool sized from `RenderPolicy`.
pub fn start_service(input: &Value) -> Result<Value, String> {
    let policy = parse_policy(input)?;
    let path = checkpoint_path()?;
    let mut guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    let explicit_workers = input.get("workers").and_then(Value::as_u64).is_some();
    if let Some(svc) = guard.as_mut() {
        let same_path = svc.checkpoint == path;
        let same_workers = !explicit_workers || svc.pool.workers() == policy.concurrency;
        if same_path && same_workers && svc.pool.is_running() {
            svc.pool.dispatch()?;
            let workers = svc.pool.workers();
            let active_policy = policy_json(&svc.pool.policy());
            let telemetry = svc.pool.telemetry();
            let jobs = svc
                .pool
                .jobs()
                .iter()
                .map(|job| state(&svc.pool, job.id))
                .collect::<Result<Vec<_>, _>>()?;
            drop(guard);
            return Ok(json!({
                "running": true,
                "already_running": true,
                "workers": workers,
                "policy": active_policy,
                "watch": watch_status_with_queue(Some(telemetry.clone())),
                "queue": telemetry,
                "jobs": jobs,
            }));
        }
        if let Some(mut old) = guard.take() {
            old.pool.shutdown();
        }
    }
    let lock_path = path.with_extension("lock");
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(lock_path)
        .map_err(|e| e.to_string())?;
    lock.lock()
        .map_err(|e| format!("lock render queue: {e}"))?;
    let mut pool = RenderExecutor::open(&path, policy.clone(), media_registry())?;
    pool.start()?;
    pool.dispatch()?;
    let workers = pool.workers();
    let telemetry = pool.telemetry();
    let jobs = pool
        .jobs()
        .iter()
        .map(|job| state(&pool, job.id))
        .collect::<Result<Vec<_>, _>>()?;
    *guard = Some(RenderService {
        pool,
        _lock: lock,
        checkpoint: path,
    });
    drop(guard);
    Ok(json!({
        "running": true,
        "already_running": false,
        "workers": workers,
        "policy": policy_json(&policy),
        "watch": watch_status_with_queue(Some(telemetry.clone())),
        "queue": telemetry,
        "jobs": jobs,
    }))
}

/// Stop the managed background parallel worker pool (and watch folder if running).
pub fn stop_service() -> Value {
    let watch = watch_stop();
    let mut guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut svc) = guard.take() {
        svc.pool.shutdown();
        let queue = svc.pool.telemetry();
        let jobs: Vec<Value> = svc
            .pool
            .jobs()
            .iter()
            .filter_map(|job| state(&svc.pool, job.id).ok())
            .collect();
        return json!({
            "running": false,
            "stopped": true,
            "workers": 0,
            "watch": watch,
            "queue": queue,
            "jobs": jobs,
        });
    }
    let path = crate::queue::home().join(CHECKPOINT_FILE);
    let queue = queue_summary(&path, default_workers() as usize).unwrap_or_else(|_| empty_queue_summary());
    json!({
        "running": false,
        "stopped": true,
        "workers": 0,
        "watch": watch,
        "queue": queue,
        "jobs": [],
    })
}

/// Enqueue one render job (or multi-preset fan-out) into the live pool or checkpoint.
pub fn enqueue_job(input: &Value) -> Result<Value, String> {
    let source = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("source is required")?;
    let source = fs::canonicalize(source).map_err(|e| format!("source: {e}"))?;
    let priority = parse_priority(input)?;
    let path = checkpoint_path()?;

    // Multi-preset fan-out when `presets` array is provided without a single `output`.
    if input.get("presets").is_some() && input.get("output").is_none() {
        let profiles = parse_watch_presets(input)?;
        let presets: Vec<RenderPreset> = profiles.iter().map(|(p, _)| p.clone()).collect();
        let mut guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(svc) = guard
            .as_mut()
            .filter(|s| s.checkpoint == path && s.pool.is_running())
        {
            let ids = svc.pool.enqueue_fanout(&source, &presets, priority)?;
            svc.pool.dispatch()?;
            let jobs = ids
                .iter()
                .map(|id| state(&svc.pool, *id))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(json!({
                "ids": ids,
                "jobs": jobs,
                "running": true,
                "workers": svc.pool.workers(),
                "queue": svc.pool.telemetry(),
            }));
        }
        drop(guard);
        let policy = parse_policy(input)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path.with_extension("lock"))
            .map_err(|e| e.to_string())?;
        lock.lock()
            .map_err(|e| format!("lock render queue: {e}"))?;
        let pool = RenderExecutor::open(&path, policy, media_registry())?;
        let ids = pool.enqueue_fanout(&source, &presets, priority)?;
        let jobs = ids
            .iter()
            .map(|id| state(&pool, *id))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(json!({
            "ids": ids,
            "jobs": jobs,
            "running": false,
            "workers": 0,
            "queue": pool.telemetry(),
        }));
    }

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
    if source == output {
        return Err("source and output must differ".into());
    }
    let (preset, container) = build_single_preset(&source, &output, input)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let mut guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(svc) = guard
        .as_mut()
        .filter(|s| s.checkpoint == path && s.pool.is_running())
    {
        if svc.pool.pending().iter().any(|job| job.output_path() == output) {
            return Err("an unfinished render already owns this output".into());
        }
        let id = svc.pool.enqueue(&source, preset, priority)?;
        svc.pool.dispatch()?;
        let mut response = state(&svc.pool, id)?;
        response["running"] = json!(true);
        response["container"] = json!(container.label());
        return Ok(response);
    }
    drop(guard);

    let policy = parse_policy(input)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path.with_extension("lock"))
        .map_err(|e| e.to_string())?;
    lock.lock()
        .map_err(|e| format!("lock render queue: {e}"))?;
    let pool = RenderExecutor::open(&path, policy, media_registry())?;
    if pool.pending().iter().any(|job| job.output_path() == output) {
        return Err("an unfinished render already owns this output".into());
    }
    let id = pool.enqueue(&source, preset, priority)?;
    let mut response = state(&pool, id)?;
    response["running"] = json!(false);
    response["container"] = json!(container.label());
    Ok(response)
}

/// Inspect live render queue status (either one job by `id` or full queue + pool state).
pub fn service_status(input: &Value) -> Result<Value, String> {
    let path = checkpoint_path()?;
    let id = number(input, "id", 0)?;
    let guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(svc) = guard
        .as_ref()
        .filter(|s| s.checkpoint == path && s.pool.is_running())
    {
        if id > 0 {
            let mut single = state(&svc.pool, id)?;
            let telemetry = svc.pool.telemetry();
            drop(guard);
            single["running"] = json!(true);
            single["watch"] = watch_status_with_queue(Some(telemetry));
            return Ok(single);
        }
        let workers = svc.pool.workers();
        let active_policy = policy_json(&svc.pool.policy());
        let telemetry = svc.pool.telemetry();
        let jobs = svc
            .pool
            .jobs()
            .iter()
            .map(|job| state(&svc.pool, job.id))
            .collect::<Result<Vec<_>, _>>()?;
        drop(guard);
        return Ok(json!({
            "running": true,
            "workers": workers,
            "policy": active_policy,
            "watch": watch_status_with_queue(Some(telemetry.clone())),
            "queue": telemetry,
            "jobs": jobs,
        }));
    }
    drop(guard);

    let workers = usize::try_from(number(input, "workers", default_workers())?)
        .map_err(|_| "workers exceeds platform range")?
        .max(1);
    if id > 0 {
        let mut single = snapshot(&path, id, workers)?;
        single["running"] = json!(false);
        single["watch"] = watch_status();
        return Ok(single);
    }
    if !path.exists() {
        return Ok(json!({
            "running": false,
            "workers": 0,
            "watch": watch_status(),
            "jobs": [],
            "queue": empty_queue_summary(),
        }));
    }
    let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let checkpoint: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let jobs = checkpoint["jobs"]
        .as_array()
        .ok_or("render queue is invalid")?;
    let states = jobs
        .iter()
        .map(|job| {
            let jid = job["id"].as_u64().ok_or("render job id is invalid")?;
            snapshot(&path, jid, workers)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let queue = states
        .first()
        .map(|entry| entry["queue"].clone())
        .unwrap_or_else(empty_queue_summary);
    Ok(json!({
        "running": false,
        "workers": 0,
        "watch": watch_status(),
        "jobs": states,
        "queue": queue,
    }))
}

/// Start, inspect, or stop continuous watch-folder rendering (RPC `render_queue_watch`).
pub fn watch_control(input: &Value) -> Result<Value, String> {
    let action = input.get("action").and_then(Value::as_str);
    if input.get("stop").and_then(Value::as_bool) == Some(true)
        || matches!(action, Some("stop" | "watch_stop"))
    {
        return Ok(watch_stop());
    }
    if input.get("status").and_then(Value::as_bool) == Some(true)
        || matches!(action, Some("status" | "watch_status"))
        || input.get("directory").is_none()
    {
        return Ok(watch_status());
    }
    let mut normalized = input.clone();
    if normalized.get("presets").is_none() {
        let container_opt = normalized
            .get("container")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let suffix_opt = normalized
            .get("output_suffix")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let (name, suffix) = if let Some(c_str) = container_opt {
            let c = OutputContainer::parse(c_str)
                .ok_or_else(|| format!("unsupported output container {c_str:?}"))?;
            let preset_name = if c.is_audio_only() { "audio" } else { "video" };
            let default_suf = format!(".rendered{}", c.default_suffix());
            (preset_name.to_owned(), suffix_opt.map(str::to_owned).unwrap_or(default_suf))
        } else if let Some(suf) = suffix_opt {
            let c = OutputContainer::from_path(Path::new(&format!("clip{suf}")))
                .ok_or_else(|| format!("unsupported watch output suffix {suf:?}"))?;
            let preset_name = if c.is_audio_only() { "audio" } else { "video" };
            (preset_name.to_owned(), suf.to_owned())
        } else {
            ("video".to_owned(), ".master.mp4".to_owned())
        };
        normalized["presets"] = json!([{"name": name, "output_suffix": suffix}]);
    }
    watch_start(&normalized)
}

pub fn watch_console() -> Result<String, String> {
    let (sender, receiver) = std::sync::mpsc::channel();
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(line) => {
                    if sender.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = sender.send("stop".into());
    });
    loop {
        match receiver.recv_timeout(Duration::from_millis(250)) {
            Ok(line) if line.trim() == "stop" => break,
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
        }
        let status = watch_status();
        writeln!(io::stdout(), "{status}").map_err(|e| e.to_string())?;
        io::stdout().flush().map_err(|e| e.to_string())?;
        if status["enabled"] == false {
            break;
        }
    }
    Ok(watch_stop().to_string())
}

fn watch_start(input: &Value) -> Result<Value, String> {
    let directory = input
        .get("directory")
        .and_then(Value::as_str)
        .ok_or("directory is required")?;
    let directory = fs::canonicalize(directory).map_err(|e| format!("watch directory: {e}"))?;
    if !directory.is_dir() {
        return Err("watch directory must be a folder".into());
    }
    let poll_ms = number(input, "poll_ms", 500)?;
    if poll_ms == 0 {
        return Err("poll_ms must be positive".into());
    }
    let policy = parse_policy(input)?;
    let workers = policy.concurrency;
    if let Some(suffixes) = input.get("ignore_suffixes") {
        let suffixes = suffixes
            .as_array()
            .ok_or("ignore_suffixes must be an array")?;
        if suffixes.iter().any(|suffix| suffix.as_str().is_none()) {
            return Err("ignore suffix must be text".into());
        }
    }
    for key in ["height", "bitrate_kbps"] {
        let value = number(input, key, if key == "height" { 0 } else { 6000 })?;
        if value > u32::MAX as u64 || (key == "bitrate_kbps" && value == 0) {
            return Err(format!("invalid watch preset {key}"));
        }
    }
    let _validated_profiles = parse_watch_presets(input)?;

    let mut guard = service().lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .as_ref()
        .is_some_and(|service| !service.thread.is_finished())
    {
        return Err("render watch is already enabled".into());
    }
    if let Some(service) = guard.take() {
        let _ = service.thread.join();
    }
    WATCH_STOP.store(false, Ordering::Release);
    let stop = Arc::new(AtomicBool::new(false));
    let status = Arc::new(Mutex::new(json!({
        "enabled": true,
        "directory": directory,
        "workers": workers,
        "ids": [],
        "source_errors": [],
        "queue": null
    })));
    let mut request = input.clone();
    request["action"] = json!("watch");
    request["persistent"] = json!(true);
    request["directory"] = json!(directory);
    let thread_stop = Arc::clone(&stop);
    let thread_status = Arc::clone(&status);
    let thread = thread::Builder::new()
        .name("render-watch".into())
        .spawn(move || {
            while !thread_stop.load(Ordering::Acquire) {
                let scan = watch_scan_step(&request);
                let mut next = match scan {
                    Ok((scan_val, live_pool_handled)) => {
                        let mut val = scan_val;
                        val["live_pool"] = json!(live_pool_handled);
                        val
                    }
                    Err(error) => json!({
                        "ids": [],
                        "source_errors": [{"source": directory, "error": error}],
                        "queue": null,
                        "live_pool": false
                    }),
                };
                let previous = thread_status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let live_handled = next["live_pool"].as_bool().unwrap_or(false);
                next["enabled"] = json!(true);
                next["directory"] = json!(directory);
                next["workers"] = json!(workers);
                *thread_status.lock().unwrap_or_else(|e| e.into_inner()) = next.clone();
                if !live_handled && next["ids"].as_array().is_some_and(|ids| !ids.is_empty()) {
                    let mut run = json!({"action":"run_selected","ids":next["ids"]});
                    for key in [
                        "workers",
                        "max_attempts",
                        "base_ms",
                        "factor",
                        "max_delay_ms",
                    ] {
                        if let Some(value) = request.get(key) {
                            run[key] = value.clone();
                        }
                    }
                    if let Err(error) = operation(&run) {
                        next["render_error"] = json!(error);
                    }
                    if let Ok(list) = operation(&json!({"action":"list"})) {
                        let current = next["ids"].as_array().cloned().unwrap_or_default();
                        let errors: Vec<Value> = list["jobs"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|job| {
                                job["state"] == "dead-lettered" && current.contains(&job["id"])
                            })
                            .map(|job| json!({"source":job["source"],"error":job["error"]}))
                            .collect();
                        next["source_errors"]
                            .as_array_mut()
                            .expect("watch errors are an array")
                            .extend(errors);
                    }
                }
                next["enabled"] = json!(true);
                next["directory"] = json!(directory);
                next["workers"] = json!(workers);
                let changed: Vec<Value> = next["settled"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .chain(next["growing"].as_array().into_iter().flatten())
                    .cloned()
                    .collect();
                let mut errors = std::collections::BTreeMap::new();
                for error in previous["source_errors"].as_array().into_iter().flatten() {
                    if !changed.contains(&error["source"])
                        && error["source"]
                            .as_str()
                            .is_some_and(|path| Path::new(path).exists())
                    {
                        errors.insert(error["source"].to_string(), error.clone());
                    }
                }
                for error in next["source_errors"].as_array().into_iter().flatten() {
                    errors.insert(error["source"].to_string(), error.clone());
                }
                next["source_errors"] = json!(errors.into_values().collect::<Vec<_>>());
                *thread_status.lock().unwrap_or_else(|e| e.into_inner()) = next;
                let mut elapsed = 0;
                while elapsed < poll_ms && !thread_stop.load(Ordering::Acquire) {
                    let step = (poll_ms - elapsed).min(50);
                    thread::sleep(Duration::from_millis(step));
                    elapsed += step;
                }
            }
        })
        .map_err(|e| format!("start render watch: {e}"))?;
    *guard = Some(WatchService {
        stop,
        status,
        thread,
    });
    drop(guard);
    Ok(watch_status())
}

fn watch_scan_step(input: &Value) -> Result<(Value, bool), String> {
    let directory = input
        .get("directory")
        .and_then(Value::as_str)
        .ok_or("directory is required")?;
    let directory = fs::canonicalize(directory).map_err(|e| format!("watch directory: {e}"))?;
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
    let profiles = parse_watch_presets(input)?;
    let priority = parse_priority(input)?;
    let detector = SettleDetector::new(WatchPolicy {
        settle_window: Duration::from_millis(settle_ms),
        ignore_suffixes: suffixes,
    });
    let scan = if input["persistent"] == true {
        LIVE_DETECTOR.with(|slot| {
            let mut slot = slot.borrow_mut();
            slot.get_or_insert(detector)
                .scan(&directory, std::time::SystemTime::now())
        })?
    } else {
        let mut detector = detector;
        detector.scan(&directory, std::time::SystemTime::now())?;
        let mut elapsed = 0;
        while elapsed < settle_ms {
            if WATCH_STOP.load(Ordering::Acquire) {
                return Err("render watch stopped".into());
            }
            let step = (settle_ms - elapsed).min(50);
            std::thread::sleep(Duration::from_millis(step));
            elapsed += step;
        }
        detector.scan(&directory, std::time::SystemTime::now())?
    };

    let path = checkpoint_path()?;
    // If the managed RenderService is running for this checkpoint, ingest directly into it.
    let mut svc_guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(svc) = svc_guard
        .as_mut()
        .filter(|s| s.checkpoint == path && s.pool.is_running())
    {
        let (ids, source_errors) =
            ingest_scanned_sources(&svc.pool, &path, &scan.settled, &profiles, priority);
        if !ids.is_empty() {
            let _ = svc.pool.dispatch();
        }
        let telemetry = svc.pool.telemetry();
        return Ok((
            json!({
                "settled": scan.settled,
                "growing": scan.growing,
                "ignored": scan.ignored,
                "source_errors": source_errors,
                "ids": ids,
                "queue": telemetry,
            }),
            true,
        ));
    }
    drop(svc_guard);

    let policy = parse_policy(input)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path.with_extension("lock"))
        .map_err(|e| e.to_string())?;
    lock.lock()
        .map_err(|e| format!("lock render queue: {e}"))?;
    let pool = RenderExecutor::open(&path, policy, media_registry())?;
    let (ids, source_errors) =
        ingest_scanned_sources(&pool, &path, &scan.settled, &profiles, priority);
    Ok((
        json!({
            "settled": scan.settled,
            "growing": scan.growing,
            "ignored": scan.ignored,
            "source_errors": source_errors,
            "ids": ids,
            "queue": pool.telemetry(),
        }),
        false,
    ))
}

fn ingest_scanned_sources(
    pool: &RenderExecutor,
    pool_path: &Path,
    settled: &[PathBuf],
    profiles: &[(RenderPreset, OutputContainer)],
    priority: i32,
) -> (Vec<u64>, Vec<Value>) {
    let mut ids = Vec::new();
    let mut source_errors = Vec::new();
    let owned_outputs: Vec<PathBuf> = pool
        .jobs()
        .into_iter()
        .map(|job| job.output_path())
        .collect();
    for source in settled {
        if source == pool_path
            || owned_outputs.contains(source)
            || source
                .extension()
                .and_then(|part| part.to_str())
                .is_some_and(|part| matches!(part, "json" | "lock" | "manifest"))
        {
            continue;
        }
        let (video_available, audio_available) = match crate::footage::read(source) {
            Ok(clip) => (!clip.frames.is_empty(), !clip.audio.is_empty()),
            Err(video_error) => match read_audio(source) {
                Ok(_) => (false, true),
                Err(audio_error) => {
                    source_errors.push(json!({
                        "source": source,
                        "error": format!("{video_error}; audio: {audio_error}")
                    }));
                    continue;
                }
            },
        };
        let selected: Vec<RenderPreset> = profiles
            .iter()
            .filter(|(_, container)| {
                (container.is_audio_only() && audio_available)
                    || (!container.is_audio_only() && video_available)
            })
            .map(|(preset, _)| preset.clone())
            .collect();
        if selected.is_empty() {
            continue;
        }
        match pool.ingest_settled(std::slice::from_ref(source), &selected, priority) {
            Ok(added) => ids.extend(added),
            Err(error) => source_errors.push(json!({"source": source, "error": error})),
        }
    }
    (ids, source_errors)
}

fn watch_stop() -> Value {
    let mut guard = service().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(service) = guard.as_ref() {
        service.stop.store(true, Ordering::Release);
    }
    WATCH_STOP.store(true, Ordering::Release);
    let service = guard.take();
    if let Some(service) = service {
        let _ = service.thread.join();
    }
    WATCH_STOP.store(false, Ordering::Release);
    drop(guard);
    watch_status()
}

fn snapshot(path: &Path, id: u64, slots: usize) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let checkpoint: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let jobs = checkpoint["jobs"]
        .as_array()
        .ok_or("render queue is invalid")?;
    let queue = queue_summary_value(&checkpoint, slots)?;
    let job = jobs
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
    let container = job["preset"]["settings"]["container"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| OutputContainer::from_path(&output).map(|c| c.label().to_owned()));
    Ok(json!({
        "id": id,
        "state": state,
        "source": job["source"],
        "output": output,
        "container": container,
        "manifest": (completed && manifest.is_file()).then_some(manifest),
        "bytes": completed.then(|| fs::metadata(&output).ok().filter(|m| m.is_file()).map(|m| m.len())).flatten(),
        "frames": frames,
        "attempts": job["attempts"],
        "error": job["last_error"],
        "progress": job["progress"],
        "queue": queue
    }))
}

fn state(pool: &RenderExecutor, id: u64) -> Result<Value, String> {
    let job = pool
        .get(id)
        .ok_or_else(|| format!("render job {id} was not found"))?;
    let outcome = pool.outcome(id);
    let output_path = job.output_path();
    let manifest = if job.state == JobState::Completed {
        Some(
            outcome
                .as_ref()
                .map(|x| x.manifest.clone())
                .unwrap_or_else(|| crate::render_queue::manifest_path(&output_path)),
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
                fs::metadata(&output_path)
                    .ok()
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
            })
            .flatten()
    });
    let container = job
        .preset
        .settings
        .get("container")
        .cloned()
        .or_else(|| OutputContainer::from_path(&output_path).map(|c| c.label().to_owned()));
    Ok(json!({
        "id": id,
        "state": job.state.label(),
        "source": job.source,
        "output": output_path,
        "container": container,
        "manifest": manifest,
        "bytes": bytes,
        "frames": frames,
        "workers": pool.workers(),
        "progress": pool.progress(id).or_else(|| (job.state == JobState::Completed).then_some(1.0)),
        "attempts": job.attempts,
        "error": job.last_error,
        "queue": pool.telemetry()
    }))
}

/// Submit, run, inspect, start/stop, watch, or cancel renders. A missing action renders now.
pub fn operation(input: &Value) -> Result<Value, String> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("render");
    match action {
        "start" => return start_service(input),
        "stop" => return Ok(stop_service()),
        "enqueue" | "submit" => return enqueue_job(input),
        "watch_start" => return watch_start(input),
        "watch_stop" => return Ok(watch_stop()),
        "watch_status" => return Ok(watch_status()),
        "watch" => return watch_scan_step(input).map(|(val, _)| val),
        "status" => return service_status(input),
        "list" => return service_status(&json!({})),
        _ => {}
    }
    let policy = parse_policy(input)?;
    let workers = policy.concurrency;
    let path = checkpoint_path()?;

    if action == "cancel" {
        let id = number(input, "id", 0)?;
        if id == 0 {
            return Err("id is required".into());
        }
        {
            let guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(svc) = guard
                .as_ref()
                .filter(|s| s.checkpoint == path && s.pool.is_running())
            {
                let existing = svc
                    .pool
                    .get(id)
                    .ok_or_else(|| format!("render job {id} was not found"))?;
                if existing.state.terminal() {
                    return Err(format!("render job {id} is already terminal"));
                }
                svc.pool.cancel(id);
                return state(&svc.pool, id);
            }
        }
        let job = snapshot(&path, id, workers)?;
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
            return snapshot(&path, id, workers);
        }
        let marker = crate::render_queue::cancel_path(&path, id);
        File::create(&marker).map_err(|e| e.to_string())?;
        return Ok(json!({"id": id, "state": "cancelling"}));
    }

    if action == "render" {
        // If a persistent background pool is running on this checkpoint, enqueue into it
        // and wait for this job to reach a terminal state.
        let running_on_same = {
            let guard = render_service().lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .is_some_and(|s| s.checkpoint == path && s.pool.is_running())
        };
        if running_on_same {
            let queued = enqueue_job(input)?;
            let id = queued["id"].as_u64().ok_or("enqueue returned no job id")?;
            let deadline = Instant::now() + Duration::from_secs(300);
            loop {
                let current = service_status(&json!({"id": id}))?;
                match current["state"].as_str() {
                    Some("completed") => return Ok(current),
                    Some("dead-lettered" | "cancelled") => {
                        return Err(current["error"]
                            .as_str()
                            .unwrap_or("render did not complete")
                            .to_owned());
                    }
                    _ => {}
                }
                if Instant::now() >= deadline {
                    return Err("render timed out waiting for pool".into());
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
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
    let mut pool = RenderExecutor::open(&path, policy, media_registry())?;
    match action {
        "render" => {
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
            let (preset, _) = build_single_preset(&source, &output, input)?;
            let priority = parse_priority(input)?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let id = pool.enqueue(&source, preset, priority)?;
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
        "run" | "run_selected" => {
            let ids: Vec<u64> = if action == "run_selected" {
                input
                    .get("ids")
                    .and_then(Value::as_array)
                    .ok_or("ids array is required")?
                    .iter()
                    .map(|id| id.as_u64().ok_or("render id must be a positive integer"))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                pool.pending().iter().map(|job| job.id).collect()
            };
            if action == "run_selected" {
                pool.restrict_to(ids.clone());
            }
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
