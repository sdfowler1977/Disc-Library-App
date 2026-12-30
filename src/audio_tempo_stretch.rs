//! File-backed audio tempo. The staging file stays on the destination
//! filesystem and is published only after the encoder and probe finish.
mod media;
mod stretch;

use crate::audio_io;
use crate::conversion_resources::{self, Profile};
use crate::memory_budget::{self, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use stretch::Stretch;

type R<T> = Result<T, String>;

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err("Audio tempo cancelled".into());
    }
    Ok(())
}

struct Stage(PathBuf);

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output.parent().unwrap_or(Path::new(""));
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Output directory: {e}"))?;
        }
        // Reserve a directory atomically. No encoder receives an existing
        // path, even if another process chooses the same temporary name.
        loop {
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".tempo-{}-{serial}", std::process::id()));
            match fs::create_dir(&dir) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage audio output: {e}")),
                Ok(()) => return Ok(Self(dir.join(output.file_name().unwrap()))),
            }
        }
    }

    fn publish(&self, output: &Path, overwrite: bool, cancel: Option<&AtomicBool>) -> R<u64> {
        let file = fs::OpenOptions::new()
            .write(true)
            .open(&self.0)
            .map_err(|e| e.to_string())?;
        file.sync_all()
            .map_err(|e| format!("Cannot sync audio output: {e}"))?;
        let bytes = file.metadata().map_err(|e| e.to_string())?.len();
        drop(file);
        check_cancel(cancel)?;
        if overwrite {
            fs::rename(&self.0, output)
        } else {
            fs::hard_link(&self.0, output)
        }
        .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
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

fn path<'a>(request: &'a Value, key: &str) -> R<&'a Path> {
    let raw = request[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Missing {key}"))?;
    let path = Path::new(raw);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path)
}

fn count(request: &Value, key: &str) -> R<usize> {
    request[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key} count"))
}

// All entry points pass the same validated, settings-resolved document.
pub(crate) fn operation(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancel(cancel)?;
    let source = path(request, "source")?;
    let output = path(request, "output")?;
    let format = AudioFormat::resolve_output(output, None)?;
    let overwrite = request["overwrite"].as_bool().unwrap_or(false);
    if !source.is_file() {
        return Err(format!("Audio source is not a file: {}", source.display()));
    }
    if let Ok(info) = output.symlink_metadata() {
        if !info.is_file() || !overwrite {
            return Err(format!(
                "Output already exists or is not a regular file: {}",
                output.display()
            ));
        }
        if source.canonicalize().map_err(|e| e.to_string())?
            == output.canonicalize().map_err(|e| e.to_string())?
        {
            return Err("The audio source and output must be different files".into());
        }
    }
    let number = |key: &str| {
        request[key]
            .as_f64()
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let flag = |key: &str| {
        request[key]
            .as_bool()
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let stretch = Stretch {
        tempo: number("tempo")?,
        preserve_pitch: flag("preserve_pitch")?,
        preserve_transients: flag("preserve_transients")?,
        window_ms: number("window_ms")?,
        search_ms: number("search_ms")?,
        transient_ms: number("transient_ms")?,
        transient_threshold: number("transient_threshold")?,
        harmonic_filter_ms: number("harmonic_filter_ms")?,
        percussive_filter_hz: number("percussive_filter_hz")?,
        sinc_lobes: count(request, "sinc_lobes")?,
    };
    let match_video = flag("match_video")?;
    let bitrate =
        u32::try_from(count(request, "bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?;
    let workers = count(request, "workers")?;
    let mut config = memory_budget::effective_config();
    if request["resource_mode"] != "auto" {
        config.mode =
            ResourceMode::parse_strict(request["resource_mode"].as_str().unwrap_or_default())
                .ok_or("Invalid resource_mode")?;
    }
    let _budget = memory_budget::enter_local_config(config);
    let mut profile = Profile::current(config);
    profile.workers = if workers == 0 {
        memory_budget::host_cpu_cores()
    } else {
        workers
    };
    let (bytes, footprint) = conversion_resources::audio_footprint(source);
    let job = profile.admit(footprint, usize::MAX, bytes)?;
    if job.schedule.workers != profile.workers && workers != 0 {
        return Err(format!(
            "Insufficient memory for {workers} requested workers"
        ));
    }
    job.schedule.run(|| {
        let mut program = media::Program::read(source)?;
        check_cancel(cancel)?;
        let mut required = footprint;
        for track in &program.media.audio {
            let frames = stretch::frames(track.frames(), stretch.tempo)?;
            // Include decoded PCM, analysis, the overlap-add bed, parallel
            // output stripes, encoding and a verification read.
            required = required
                .saturating_add((track.samples.len() as u64).saturating_mul(64))
                .saturating_add(
                    (frames as u64)
                        .saturating_mul(track.channels as u64)
                        .saturating_mul(48),
                );
            if bitrate != 0 {
                format.validate_bitrate_kbps(bitrate, Some(track.channels), true)?;
                if matches!(format, AudioFormat::Mp4 | AudioFormat::M4a)
                    && !matches!(track.channels, 1..=6 | 8)
                {
                    return Err(
                        "Use zero bitrate for lossless audio with this channel layout".into(),
                    );
                }
            }
        }
        job.ensure(required)?;
        let mut tracks = Vec::new();
        for track in &mut program.media.audio {
            let before = track.frames();
            let original = track
                .source_f64_samples
                .take()
                .unwrap_or_else(|| track.samples.iter().copied().map(f64::from).collect());
            let (rendered, attacks) = stretch.render(
                &original,
                track.channels,
                track.sample_rate,
                &job.schedule,
                cancel,
            )?;
            track.samples = rendered.iter().map(|&s| s as f32).collect();
            if track.source_pcm_bits == Some(64)
                || (!track.source_pcm_float && track.source_pcm_bits == Some(32))
            {
                track.source_f64_samples = Some(rendered);
            }
            tracks.push(json!({
                "input_frames":before, "output_frames":track.frames(),
                "sample_rate":track.sample_rate, "channels":track.channels,
                "duration_seconds":track.frames() as f64 / f64::from(track.sample_rate),
                "protected_attacks":attacks, "language":String::from_utf8_lossy(&track.language),
                "name":track.name, "default":program.defaults[tracks.len()],
            }));
        }
        check_cancel(cancel)?;
        let stage = Stage::new(output)?;
        let video_tempo = if match_video { stretch.tempo } else { 1.0 };
        let video = program.write(
            source,
            &stage.0,
            format,
            bitrate,
            stretch.tempo,
            video_tempo,
            cancel,
        )?;
        let size = stage.publish(output, overwrite, cancel)?;
        Ok(json!({
            "operation":"audio_tempo_stretch", "output":output, "format":format.extension(),
            "tempo":stretch.tempo, "preserve_pitch":stretch.preserve_pitch,
            "preserve_transients":stretch.preserve_transients, "match_video":match_video,
            "tracks":tracks, "audio_tracks":tracks.len(), "video":video, "bytes_written":size,
            "requested_workers":workers, "workers":job.schedule.workers,
            "workers_used":job.schedule.observed_workers(), "resource_mode":config.mode.key(),
            "resources":job.receipt(),
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_at_publication_and_a_competing_writer_leave_the_file_alone() {
        let dir = std::env::temp_dir().join(format!("tempo-publish-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let output = dir.join("recording.wav");
        let stage = Stage::new(&output).unwrap();
        fs::write(&stage.0, b"replacement").unwrap();
        fs::write(&output, b"competing writer").unwrap();
        let cancel = AtomicBool::new(true);
        assert!(stage
            .publish(&output, true, Some(&cancel))
            .unwrap_err()
            .contains("cancelled"));
        assert_eq!(fs::read(&output).unwrap(), b"competing writer");
        assert!(stage.publish(&output, false, None).is_err());
        assert_eq!(fs::read(&output).unwrap(), b"competing writer");
        drop(stage);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_file(output).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
