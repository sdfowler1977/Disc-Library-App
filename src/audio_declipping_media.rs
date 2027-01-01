//! File operation shared by the operations panel, CLI and served requests.
//! Publication is the final fallible step. No destination is opened for writing.

mod matroska;
mod movie;
mod pcm;

use crate::audio_io;
use crate::disc::{Io, R};
use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_declipping::{self, Settings};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn count(input: &Value, key: &str) -> R<Option<usize>> {
    input
        .get(key)
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("{key} must be an unsigned whole number"))
        })
        .transpose()
}

fn settings(input: &Value) -> R<Settings> {
    let number = |key: &str, default: f64| match input.get(key) {
        None => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| format!("{key} must be a number")),
    };
    let base = Settings::default();
    let threshold = number("threshold", base.threshold)?;
    let settings = Settings {
        threshold,
        negative_threshold: number("negative_threshold", threshold)?,
        sensitivity: number("sensitivity", base.sensitivity)?,
        min_run: count(input, "min_run")?.unwrap_or(base.min_run),
        headroom_db: number("headroom_db", base.headroom_db)?,
        max_lift_db: number("max_lift_db", base.max_lift_db)?,
    };
    settings.validate()?;
    Ok(settings)
}

pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for field in values.keys() {
        if !matches!(
            field.as_str(),
            "threshold"
                | "negative_threshold"
                | "sensitivity"
                | "min_run"
                | "max_lift_db"
                | "headroom_db"
                | "workers"
                | "resource_mode"
        ) {
            return Err(format!(
                "Cannot save {field} as an audio_declipping default"
            ));
        }
    }
    let input = Value::Object(values.clone());
    settings(&input)?;
    count(&input, "workers")?;
    if let Some(mode) = input.get("resource_mode") {
        if !matches!(
            mode.as_str(),
            Some("auto" | "standard" | "performance" | "yolo")
        ) {
            return Err("Invalid resource_mode".into());
        }
    }
    Ok(())
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Audio declipping cancelled".into())
    } else {
        Ok(())
    }
}

fn extension(path: &Path) -> R<String> {
    path.extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| format!("Missing extension on {}", path.display()))
}

/// Suggest a lossless destination when the source codec cannot be written
/// back without further compression. The path remains editable in the panel.
pub(crate) fn output_name(source: &str) -> String {
    let file = Path::new(source);
    let stem = file
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Recording");
    let ext = extension(file).unwrap_or_default();
    let suffix = match ext.as_str() {
        "wav" | "wave" | "flac" | "alac" | "aif" | "aiff" | "aifc" | "mka" | "mkv" | "mp4"
        | "mov" | "m4a" | "m4b" | "m4v" | "avi" => ext.as_str(),
        _ => "wav",
    };
    format!("{stem}-declipped.{suffix}")
}

struct Stage {
    dir: PathBuf,
    media: PathBuf,
}

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent = output.parent().ok_or("Invalid output path")?;
        let ext = extension(output)?;
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).msg()?;
        }
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".declipping-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => {
                    return Ok(Self {
                        media: dir.join(format!("audio.{ext}")),
                        dir,
                    })
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn publish(&self, output: &Path, overwrite: bool, stop: &AtomicBool) -> R<()> {
        let file = File::options().write(true).open(&self.media).msg()?;
        if file.metadata().msg()?.len() == 0 {
            return Err("Empty audio delivery".into());
        }
        file.sync_all().msg()?;
        drop(file);
        check(stop)?;
        if overwrite {
            fs::rename(&self.media, output).msg()
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&self.media, output).msg()
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.media);
        let _ = fs::remove_dir(&self.dir);
    }
}

fn validate_output(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    audio_io::refuse_parent_dir_segments(output, "output")?;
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

struct Job<'a> {
    source: &'a Path,
    stage: Option<&'a Path>,
    track: Option<usize>,
    settings: Settings,
    workers: usize,
    stop: &'a AtomicBool,
    reports: Vec<Value>,
    video: bool,
    audio_tracks: usize,
}

impl Job<'_> {
    fn select(&mut self, tracks: usize, video: bool) -> R<()> {
        if tracks == 0 {
            return Err("Source contains no audio tracks".into());
        }
        if self.track.is_some_and(|i| i >= tracks) {
            return Err(format!(
                "Requested track is outside the {tracks} audio tracks"
            ));
        }
        self.audio_tracks = tracks;
        self.video = video;
        Ok(())
    }

    fn selected(&self, index: usize) -> bool {
        self.track.is_none_or(|i| index == i)
    }

    fn repair(
        &mut self,
        index: usize,
        pcm: &mut [f64],
        channels: usize,
        rate: u32,
        integer_bits: Option<u16>,
    ) -> R<bool> {
        check(self.stop)?;
        if rate == 0 {
            return Err("Missing audio sample rate".into());
        }
        let mut settings = self.settings;
        // Positive full scale is one code below +1 in signed integer PCM.
        if let Some(bits) = integer_bits {
            if settings.threshold == 1.0 {
                settings.threshold = 1.0 - 2f64.powi(1 - i32::from(bits));
            }
        }
        let _edits = BudgetLease::reserve(
            "Peak interpolation",
            audio_declipping::peak_workspace_bytes(pcm.len()),
            false,
        )?;
        let stats = audio_declipping::repair(pcm, channels, settings, self.workers, self.stop)?;
        check(self.stop)?;
        self.reports.push(json!({
            "track": index, "sample_rate": rate, "channels": channels, "frames": pcm.len() / channels,
            "positive_runs": stats.positive_runs, "negative_runs": stats.negative_runs,
            "clipped_samples": stats.clipped_samples, "repaired_samples": stats.repaired_samples,
            "unresolved_runs": stats.unresolved_runs, "input_peak": stats.input_peak,
            "reconstructed_peak": stats.reconstructed_peak, "gain": stats.gain,
            "output_peak": stats.reconstructed_peak * stats.gain, "workers_used": stats.workers_used,
            "isa": audio_declipping::isa_label(),
        }));
        Ok(stats.repaired_samples != 0)
    }

    fn copy(&self, input: &mut File, output: &mut File, mut bytes: u64) -> R<()> {
        let mut block = [0u8; 64 * 1024];
        while bytes > 0 {
            check(self.stop)?;
            let n = bytes.min(block.len() as u64) as usize;
            input.read_exact(&mut block[..n]).msg()?;
            output.write_all(&block[..n]).msg()?;
            bytes -= n as u64;
        }
        Ok(())
    }

    fn copy_source(&self, output: &Path) -> R<File> {
        let mut src = File::open(self.source).msg()?;
        let mut out = File::create_new(output).msg()?;
        let size = src.metadata().msg()?.len();
        self.copy(&mut src, &mut out, size)?;
        Ok(out)
    }

    fn require_container(&self, choices: &[&str]) -> R<()> {
        if let Some(output) = self.stage {
            if !choices.contains(&extension(output)?.as_str()) {
                return Err(format!(
                    "Preserve the source container using .{}",
                    choices.join(" or .")
                ));
            }
        }
        Ok(())
    }

    fn process(&mut self) -> R<()> {
        let mut file = File::open(self.source).msg()?;
        let mut head = [0; 12];
        file.read_exact(&mut head)
            .map_err(|_| "Truncated audio source")?;
        if matches!(&head[..4], b"RIFF" | b"RF64") && matches!(&head[8..], b"WAVE" | b"AVI ") {
            let avi = &head[8..] == b"AVI ";
            let output = self.stage.map(extension).transpose()?;
            if avi || matches!(output.as_deref(), None | Some("wav" | "wave")) {
                self.require_container(if avi { &["avi"] } else { &["wav", "wave"] })?;
                return pcm::riff(self, &mut file, &head);
            }
        }
        if matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"wide" | b"mdat" | b"free" | b"skip"
        ) {
            return movie::iso(self);
        }
        if head[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
            return matroska::process(self);
        }
        self.audio()
    }

    // Other standalone codecs use the shared decoders. A lossless delivery
    // avoids adding encoder priming, padding or new lossy peak overshoots.
    fn audio(&mut self) -> R<()> {
        let (_, bytes) = crate::conversion_resources::audio_footprint(self.source);
        let _source = BudgetLease::reserve("Audio source", bytes, false)?;
        let (mut program, defaults) = audio_io::read_media_container_order(self.source)?;
        if program.has_video() {
            return Err("Use MP4, MOV, Matroska or PCM AVI for video declipping".into());
        }
        self.select(program.audio.len(), false)?;
        let mut changed = false;
        for (index, tr) in program.audio.iter_mut().enumerate() {
            if !self.selected(index) {
                continue;
            }
            let _samples = BudgetLease::reserve(
                "Audio samples",
                (tr.samples.len() as u64).saturating_mul(std::mem::size_of::<f64>() as u64),
                false,
            )?;
            let mut pcm = tr
                .source_f64_samples
                .take()
                .unwrap_or_else(|| tr.samples.iter().copied().map(f64::from).collect());
            changed |= self.repair(index, &mut pcm, tr.channels, tr.sample_rate, None)?;
            for (out, value) in tr.samples.iter_mut().zip(pcm) {
                *out = value as f32;
            }
        }
        if let Some(path) = self.stage {
            let format = AudioFormat::resolve_output(path, None)?;
            if !matches!(
                format,
                AudioFormat::Wav
                    | AudioFormat::Flac
                    | AudioFormat::Alac
                    | AudioFormat::Aiff
                    | AudioFormat::Aifc
                    | AudioFormat::Mkv
                    | AudioFormat::Mov
            ) {
                return Err(
                    "Choose WAV, FLAC, ALAC, AIFF, AIFC, MKA or MOV for lossless audio".into(),
                );
            }
            check(self.stop)?;
            if !changed && AudioFormat::from_path(self.source) == Some(format) {
                self.copy_source(path)?;
                return Ok(());
            }
            audio_io::write_media_preserving_order(path, &program, &defaults, None, 0)?;
            self.verify_audio(path, &program.audio)?;
        }
        Ok(())
    }

    fn verify_audio(&self, path: &Path, tracks: &[crate::audio_mastering::Soundtrack]) -> R<()> {
        check(self.stop)?;
        let (out, _) = audio_io::read_media_container_order(path)?;
        if out.audio.len() != tracks.len()
            || out.audio.iter().zip(tracks).any(|(a, b)| {
                a.channels != b.channels
                    || a.sample_rate != b.sample_rate
                    || a.frames() != b.frames()
                    || a.samples
                        .iter()
                        .zip(&b.samples)
                        // 2 LSBs of signed 24-bit integer PCM (1 LSB = 2^-23 = 1/8388608).
                        .any(|(x, y)| !x.is_finite() || (x - y).abs() > 2.0 / 8388608.0)
            })
        {
            return Err("Rendered audio changed the track layout, duration or samples".into());
        }
        Ok(())
    }
}

pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let local = AtomicBool::new(false);
    let stop = cancel.unwrap_or(&local);
    check(stop)?;
    let path = |field: &str| {
        input[field]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide a {field} path"))
    };
    let source = path("source")?;
    audio_io::refuse_parent_dir_segments(source, "source")?;
    if !source.is_file() {
        return Err(format!(
            "Missing audio source or not a file: {}",
            source.display()
        ));
    }
    let action = input["action"].as_str().unwrap_or("render");
    let output = match action {
        "render" => Some(path("output")?),
        "analyze" if input.get("output").is_none() && input.get("overwrite").is_none() => None,
        "analyze" => return Err("Analysis does not take output or overwrite".into()),
        _ => return Err("Unknown declipping action".into()),
    };
    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    let settings = settings(input)?;
    let mut config = memory_budget::effective_config();
    if let Some(mode) = input["resource_mode"].as_str().filter(|&m| m != "auto") {
        config.mode = ResourceMode::parse_strict(mode).ok_or("Invalid resource_mode")?;
    }
    let _config = memory_budget::enter_local_config(config);
    let requested = count(input, "workers")?.unwrap_or(0);
    let workers = if requested == 0 {
        memory_budget::host_cpu_cores()
    } else {
        requested
    };
    let stage = output
        .map(|out| {
            validate_output(source, out, overwrite)?;
            Stage::new(out)
        })
        .transpose()?;
    let mut job = Job {
        source,
        stage: stage.as_ref().map(|s| s.media.as_path()),
        track: count(input, "track")?,
        settings,
        workers,
        stop,
        reports: Vec::new(),
        video: false,
        audio_tracks: 0,
    };
    let policy = memory_budget::shared_system_policy();
    let transfer = memory_budget::delivery_chunk_bytes(&policy, 64 << 10);
    let mut schedule = ConversionSchedule::new(workers, transfer);
    schedule.memory_bytes = policy.system_ceiling();
    schedule.run(|| job.process())?;
    let sum = |key: &str| {
        job.reports
            .iter()
            .filter_map(|row| row[key].as_u64())
            .sum::<u64>()
    };
    let response = json!({
        "action":action, "source":source, "output":output, "video":job.video,
        "audio_tracks":job.audio_tracks, "tracks":job.reports,
        "positive_runs":sum("positive_runs"), "negative_runs":sum("negative_runs"),
        "clipped_samples":sum("clipped_samples"), "repaired_samples":sum("repaired_samples"),
        "unresolved_runs":sum("unresolved_runs"),
        "threshold":settings.threshold, "negative_threshold":settings.negative_threshold,
        "sensitivity":settings.sensitivity, "min_run":settings.min_run,
        "headroom_db":settings.headroom_db,"max_lift_db":settings.max_lift_db,
        "resource_mode":config.mode.key(), "workers":workers, "requested_workers":requested,
    });
    check(stop)?;
    if let (Some(stage), Some(output)) = (&stage, output) {
        stage.publish(output, overwrite, stop)?;
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{BudgetConfig, Ceiling};

    /// `Job::repair` must reserve the solver's true peak workspace
    /// (`audio_declipping::peak_workspace_bytes`) under the active R16 memory
    /// budget rather than an underestimated per-sample figure.
    #[test]
    fn audio_declipping_media_enforces_true_peak_workspace_budget() {
        let frames = 4096usize;
        let mut pcm: Vec<f64> = (0..frames)
            .map(|i| (1.25 * (i as f64 * std::f64::consts::TAU / 48.0).sin()).clamp(-1.0, 1.0))
            .collect();
        let stop = AtomicBool::new(false);
        let source = Path::new("synthetic.wav");

        // A ceiling matching the old underestimated 32 B/sample (+ 8 B/sample
        // input buffer) must be rejected now that the true peak is reserved.
        let underestimated_budget = (frames as u64) * 40;
        {
            let _guard = memory_budget::enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(underestimated_budget),
                reserve: Some(0),
            });
            let mut job = Job {
                source,
                stage: None,
                track: None,
                settings: Settings::default(),
                workers: 1,
                stop: &stop,
                reports: Vec::new(),
                video: false,
                audio_tracks: 1,
            };
            let err = job
                .repair(0, &mut pcm, 1, 48_000, None)
                .expect_err("underestimated 40 B/sample budget must fail");
            assert!(
                err.to_lowercase().contains("budget") || err.to_lowercase().contains("memory"),
                "unexpected error: {err}"
            );
        }

        // A ceiling covering `peak_workspace_bytes` succeeds cleanly.
        let sufficient_budget = audio_declipping::peak_workspace_bytes(frames) + 65_536;
        {
            let _guard = memory_budget::enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(sufficient_budget),
                reserve: Some(0),
            });
            let mut job = Job {
                source,
                stage: None,
                track: None,
                settings: Settings::default(),
                workers: 1,
                stop: &stop,
                reports: Vec::new(),
                video: false,
                audio_tracks: 1,
            };
            assert!(job.repair(0, &mut pcm, 1, 48_000, None).unwrap());
        }
    }
}
