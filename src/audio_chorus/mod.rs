// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! File-backed chorus shared by the operations panel, command line and server.
mod delay;
mod matroska;
mod wave;

use crate::audio_io;
use crate::conversion_resources::{audio_footprint, Profile};
use crate::media_pipeline::{
    mkv, mp4,
    source::{self, SourceKind},
};
use crate::memory_budget::{self, ResourceMode};
use delay::Chorus;
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

type R<T> = Result<T, String>;

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err("Chorus cancelled".into())
    } else {
        Ok(())
    }
}

pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for key in ["source", "output", "track", "overwrite"] {
        if fields.contains_key(key) {
            return Err(format!(
                "{key} must be specified for the current chorus operation"
            ));
        }
    }
    if let (Some(delay), Some(depth)) = (
        fields.get("delay_ms").and_then(Value::as_f64),
        fields.get("depth_ms").and_then(Value::as_f64),
    ) {
        if depth > delay {
            return Err("depth_ms cannot exceed delay_ms".into());
        }
    }
    Ok(())
}

fn count(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|x| x.try_into().ok())
        .ok_or_else(|| format!("Invalid {key} count"))
}

fn settings(value: &Value) -> R<Chorus> {
    let number = |key: &str| value[key].as_f64().ok_or_else(|| format!("Invalid {key}"));
    let effect = Chorus {
        voices: count(value, "voices")?,
        delay_ms: number("delay_ms")?,
        rate_hz: number("rate_hz")?,
        depth_ms: number("depth_ms")?,
        stereo_spread: number("stereo_spread")?,
        feedback: number("feedback")?,
        mix: number("mix")?,
    };
    effect.validate()?;
    Ok(effect)
}

fn check_target(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    match output.symlink_metadata() {
        Ok(meta) if !meta.is_file() => Err("Chorus output must be a regular file".into()),
        Ok(_) if disc_os_ffi::fs::same_file_identity(source, output) => {
            Err("Chorus output must differ from the source".into())
        }
        Ok(_) if !overwrite => Err(format!("Output already exists: {}", output.display())),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    }
}

fn stage_parent(output: &Path) -> &Path {
    output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn flush_staged_file(part: &Path) -> R<u64> {
    // Open with write access without truncating so FlushFileBuffers succeeds
    // on Windows as well as fsync on Unix.
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(part)
        .map_err(|e| format!("Cannot open chorus output for flush: {e}"))?;
    file.sync_all()
        .map_err(|e| format!("Cannot flush chorus output: {e}"))?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    drop(file);
    Ok(size)
}

// Own a private directory on the destination filesystem. Even the encoders
// which create several scratch files never open the destination for writing.
struct Stage(PathBuf);

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let dir = stage_parent(output);
        fs::create_dir_all(dir).map_err(|e| format!("Cannot create output directory: {e}"))?;
        loop {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!(".chorus-{}-{serial}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage chorus output: {e}")),
            }
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn operation(x: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancel(cancel)?;
    let effect = settings(x)?;
    let source = Path::new(x["source"].as_str().ok_or("Missing source")?);
    let output = Path::new(x["output"].as_str().ok_or("Missing output")?);
    audio_io::refuse_parent_dir_segments(source, "source")?;
    audio_io::refuse_parent_dir_segments(output, "output")?;
    if !source.is_file() {
        return Err(format!("Missing chorus source file: {}", source.display()));
    }
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    check_target(source, output, overwrite)?;
    let format = AudioFormat::resolve_output(output, x["format"].as_str())?;
    let bitrate = u32::try_from(count(x, "bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?;
    let selected = x.get("track").map(|_| count(x, "track")).transpose()?;
    let workers = count(x, "workers")?;
    let mut budget = memory_budget::shared_config();
    if let Some(name) = x["resource_mode"].as_str().filter(|s| *s != "auto") {
        budget.mode = ResourceMode::parse_strict(name).ok_or("Invalid resource_mode")?;
    }
    let mut profile = Profile::current(budget);
    if workers != 0 {
        profile.workers = workers;
    } else if profile.mode.is_yolo() {
        profile.workers = memory_budget::host_cpu_cores();
    }
    let (bytes, fixed) = audio_footprint(source);
    let voice_bytes = effect
        .voices
        .checked_mul(std::mem::size_of::<(f64, f64)>())
        .ok_or("Chorus voice storage overflow")? as u64;
    let job = profile.admit(fixed.saturating_add(voice_bytes), usize::MAX, bytes)?;
    if workers != 0 && job.schedule.workers != workers {
        return Err(format!("Insufficient memory for {workers} chorus workers"));
    }

    let render = Render {
        source,
        output,
        selected,
        effect,
        format,
        bitrate,
        workers,
        overwrite,
        cancel,
    };
    job.schedule
        .run(|| render.run(&job, fixed.saturating_add(voice_bytes)))
}

// When the movie container is retained, only audio needs decoding. Keep the
// original track tables available even for pictures the audio reader can't
// decode, and never silently deliver an audio-only file for a movie.
enum Container {
    Movie,
    Matroska(mkv::MkvMetadata),
    Conversion,
}

struct Render<'a> {
    source: &'a Path,
    output: &'a Path,
    selected: Option<usize>,
    effect: Chorus,
    format: AudioFormat,
    bitrate: u32,
    workers: usize,
    overwrite: bool,
    cancel: Option<&'a AtomicBool>,
}

impl Render<'_> {
    fn read(&self) -> R<(audio_io::MediaProgram, Vec<bool>, Container, bool)> {
        let source = self.source;
        let video = match source::detect(source) {
            Ok(SourceKind::Mp4) => {
                let tracks = mp4::read_tracks(source)?;
                let count = tracks.iter().filter(|t| t.is_video()).count();
                if matches!(
                    self.format,
                    AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac
                ) {
                    let (audio, flags) = audio_io::movie_audio(source, &tracks, false)?;
                    return Ok((
                        audio_io::MediaProgram::audio_only(audio),
                        flags,
                        Container::Movie,
                        count != 0,
                    ));
                }
                count
            }
            Ok(SourceKind::Matroska) => {
                let meta = mkv::read_mkv_metadata(source)?;
                let count = meta.tracks.iter().filter(|t| t.track_type == 1).count();
                if self.format == AudioFormat::Mkv {
                    let (audio, flags) = audio_io::matroska_audio(source, false)?;
                    return Ok((
                        audio_io::MediaProgram::audio_only(audio),
                        flags,
                        Container::Matroska(meta),
                        count != 0,
                    ));
                }
                count
            }
            _ => 0,
        };
        let (program, flags) = audio_io::read_media_container_order(source)?;
        let has_video = program.has_video();
        if video > usize::from(has_video) {
            return Err("Keep the source movie container to retain all video tracks".into());
        }
        Ok((program, flags, Container::Conversion, has_video))
    }

    fn run(&self, job: &crate::conversion_resources::Job, fixed: u64) -> R<Value> {
        let (mut program, defaults, container, video) = self.read()?;
        let effect = self.effect;
        let cancel = self.cancel;
        check_cancel(cancel)?;
        if self.selected.is_some_and(|i| i >= program.audio.len()) {
            return Err(format!(
                "track is out of range for {} audio tracks",
                program.audio.len()
            ));
        }
        let extension = self.output.extension().ok_or("Missing output extension")?;
        if video && (!self.format.supports_video() || extension.eq_ignore_ascii_case("mka")) {
            return Err("Choose MP4, MOV or MKV to preserve the video".into());
        }
        if self.bitrate != 0 && !self.format.uses_lossy_bitrate() {
            return Err(format!(
                "{} does not use bitrate_kbps",
                self.format.extension()
            ));
        }
        // Decoded samples, exact PCM, wet history, parallel blocks and codec
        // buffers can be larger than the compressed input by orders of magnitude.
        let samples = program
            .audio
            .iter()
            .map(|t| t.samples.len() as u64)
            .fold(0u64, u64::saturating_add);
        job.ensure(fixed.saturating_add(samples.saturating_mul(48)))?;
        let wave = wave::Source::read(self.source, &mut program.audio[0])?;
        let mut tracks = Vec::new();
        for (index, track) in program.audio.iter_mut().enumerate() {
            let process = self.selected.is_none_or(|n| n == index);
            if process {
                effect.apply(track, &job.schedule, cancel)?;
                // The shared pool falls back to the caller if the OS cannot
                // start its threads. Never claim an explicit count in that case.
                if effect.mix != 0.0
                    && job.schedule.observed_workers() < self.workers.min(track.frames())
                {
                    return Err(format!(
                        "Cannot start the requested {} chorus workers",
                        self.workers
                    ));
                }
            }
            tracks.push(json!({
                "track": index, "processed": process, "sample_rate": track.sample_rate,
                "channels": track.channels, "frames": track.frames(), "language": String::from_utf8_lossy(&track.language),
                "name": track.name, "default": defaults[index],
            }));
        }
        check_cancel(cancel)?;
        let stage = Stage::new(self.output)?;
        let part = stage.0.join("result").with_extension(extension);
        match container {
            Container::Movie => self.movie(&stage, &part, program, &defaults)?,
            Container::Matroska(meta) => matroska::write(
                self.source,
                &part,
                &meta,
                &program.audio,
                self.selected,
                effect.mix == 0.0,
                cancel,
            )?,
            Container::Conversion => {
                if let Some(wav) = wave.filter(|_| self.format == AudioFormat::Wav) {
                    wav.write(&part, &program.audio[0], cancel)?;
                } else {
                    // Shared encoders perform their own complete output verification.
                    audio_io::write_media_preserving_order(
                        &part,
                        &program,
                        &defaults,
                        None,
                        self.bitrate,
                    )?;
                    return self.publish(job, &part, tracks, video);
                }
            }
        }
        check_cancel(cancel)?;
        audio_io::verify_output_file(&part, self.format, video, tracks.len())?;
        self.publish(job, &part, tracks, video)
    }

    fn movie(
        &self,
        stage: &Stage,
        part: &Path,
        mut program: audio_io::MediaProgram,
        defaults: &[bool],
    ) -> R<()> {
        let sound = stage.0.join(if self.bitrate == 0 {
            "sound.alac"
        } else {
            "sound.m4a"
        });
        let bypass =
            self.effect.mix == 0.0 && self.bitrate == 0 && self.format != AudioFormat::Alac;
        // A standalone ALAC delivery needs every stream in the requested
        // codec. Movie tracks outside the selection remain packet copies.
        let selected = self
            .selected
            .filter(|_| self.format != AudioFormat::Alac && !bypass);
        if !bypass {
            let flags = if let Some(i) = selected {
                let track = program.audio.swap_remove(i);
                program.audio = vec![track];
                &defaults[i..=i]
            } else {
                defaults
            };
            audio_io::write_media_preserving_order(&sound, &program, flags, None, self.bitrate)?;
            check_cancel(self.cancel)?;
        }
        crate::engine_cli::movie_soundtracks(
            self.source,
            if bypass { self.source } else { &sound },
            part,
            self.format,
            selected,
            bypass,
            &|| check_cancel(self.cancel),
        )
    }

    fn publish(
        &self,
        job: &crate::conversion_resources::Job,
        part: &Path,
        tracks: Vec<Value>,
        video: bool,
    ) -> R<Value> {
        check_cancel(self.cancel)?;
        let size = flush_staged_file(part)?;
        let effect = self.effect;
        let response = json!({
            "output": self.output, "bytes": size, "format": self.format.extension(),
            "bitrate_kbps": self.bitrate,
            "audio_tracks": tracks.len(), "tracks": tracks, "video_preserved": video,
            "voices": effect.voices, "delay_ms": effect.delay_ms, "rate_hz": effect.rate_hz,
            "depth_ms": effect.depth_ms, "stereo_spread": effect.stereo_spread,
            "feedback": effect.feedback, "mix": effect.mix, "workers": job.schedule.workers,
            "workers_used": job.schedule.observed_workers(), "resource_mode": job.profile.mode.key(),
            "resources": job.receipt(),
        });
        check_target(self.source, self.output, self.overwrite)?;
        check_cancel(self.cancel)?;
        if self.overwrite {
            fs::rename(part, self.output)
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(part, self.output)
        }
        .map_err(|e| format!("Cannot publish chorus output: {e}"))?;
        Ok(response)
    }
}

#[cfg(test)]
mod tests;
