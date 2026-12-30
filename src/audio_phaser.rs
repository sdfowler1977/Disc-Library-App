//! Offline audio phaser. All entry points share the same parameter checks,
//! per-operation CPU schedule, cancellation token and atomic publication.
mod filters;
mod matroska;
#[cfg(test)]
mod tests;
mod wave;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::disc::{Io, R};
use crate::media_pipeline::{compute::ConversionSchedule, mp4};
use crate::memory_budget::{self, BudgetPolicy, DispatchLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use filters::Phaser;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Clone, Copy)]
struct Config {
    stages: usize,
    rate_hz: f64,
    depth: f64,
    center_hz: f64,
    feedback: f64,
    stereo_phase_deg: f64,
    mix: f64,
}

fn count(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key} for this host"))
}

impl Config {
    fn read(x: &Value) -> R<Self> {
        // The registry has already supplied missing defaults. Check the
        // merged values too, including those supplied by a settings file.
        crate::operation_contract::check("audio_phaser", x, false)?;
        let number = |key: &str| x[key].as_f64().ok_or_else(|| format!("Missing {key}"));
        Ok(Self {
            stages: count(x, "stages")?,
            rate_hz: number("rate_hz")?,
            depth: number("depth")?,
            center_hz: number("center_hz")?,
            feedback: number("feedback")?,
            stereo_phase_deg: number("stereo_phase_deg")?,
            mix: number("mix")?,
        })
    }
}

pub fn arguments(args: &[String]) -> R<String> {
    if let [body] = args {
        if body.trim_start().starts_with('{') {
            return Ok(body.clone());
        }
    }
    let [source, output, flags @ ..] = args else {
        return Err("Use --audio-phaser SOURCE OUTPUT [OPTIONS] or a JSON object".into());
    };
    let mut fields = json!({"source":source,"output":output});
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected an option, got {flag}"))?
            .replace('-', "_");
        if fields.get(&key).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
        fields[&key] = match key.as_str() {
            "overwrite" => Value::Bool(true),
            "resource_mode" => Value::String(flags.next().ok_or("Missing resource mode")?.clone()),
            "track" | "workers" | "bitrate_kbps" | "stages" | "rate_hz" | "depth" | "center_hz"
            | "feedback" | "stereo_phase_deg" | "mix" => {
                let raw = flags
                    .next()
                    .ok_or_else(|| format!("Missing value for {flag}"))?;
                serde_json::from_str(raw).map_err(|_| format!("Invalid number for {flag}"))?
            }
            _ => return Err(format!("Unknown audio_phaser option {flag}")),
        };
    }
    Ok(fields.to_string())
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        Err("Audio phaser cancelled".into())
    } else {
        Ok(())
    }
}

struct Render<'a> {
    config: Config,
    track: Option<usize>,
    bitrate_kbps: u32,
    stop: &'a AtomicBool,
    policy: BudgetPolicy,
    schedule: ConversionSchedule,
}

impl Render<'_> {
    fn reserve(&self, bytes: u64) -> R<DispatchLease> {
        memory_budget::reserve_dispatch(&self.policy, bytes, None)
            .map_err(|e| format!("Audio phaser memory budget: {e}"))
    }

    fn selected(&self, index: usize) -> bool {
        self.track.is_none_or(|track| track == index)
    }

    fn validate_tracks(&self, tracks: usize) -> R<()> {
        if tracks == 0 {
            return Err("Source has no audio tracks".into());
        }
        if self.track.is_some_and(|index| index >= tracks) {
            return Err(format!(
                "Invalid track, source has {tracks} audio tracks numbered from zero"
            ));
        }
        Ok(())
    }

    fn processor(
        &self,
        rate: u32,
        channels: usize,
        mask: Option<u32>,
    ) -> R<(Phaser, DispatchLease)> {
        let stages = if self.config.mix == 0.0 {
            0
        } else {
            self.config.stages
        };
        let bytes = stages
            .checked_mul(8)
            .and_then(|n| n.checked_add(256))
            .and_then(|n| n.checked_mul(channels))
            .ok_or("Phaser stages exceed addressable memory")?;
        let lease = self.reserve(bytes as u64)?;
        Ok((Phaser::new(self.config, rate, channels, mask)?, lease))
    }

    fn block_frames(&self, channels: usize) -> usize {
        // Two coefficient pairs, input, output and encoded PCM per frame.
        (self.schedule.io_bytes / (32 + 24 * channels)).max(1)
    }

    fn filter(&self, track: &mut Soundtrack) -> R<()> {
        let channels = track.channels;
        if channels == 0 || track.frames() == 0 || !track.samples.len().is_multiple_of(channels) {
            return Err("Empty or incomplete audio track".into());
        }
        let (mut processor, _state) =
            self.processor(track.sample_rate, channels, track.channel_mask)?;
        let block = self.block_frames(channels) * channels;
        for (i, samples) in track.samples.chunks_mut(block).enumerate() {
            check(self.stop)?;
            let mut converted;
            let exact = if let Some(exact) = track.source_f64_samples.as_mut() {
                exact
                    .get_mut(i * block..i * block + samples.len())
                    .ok_or("Incomplete floating-point track")?
            } else {
                converted = samples.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
                &mut converted[..]
            };
            processor.process(exact, &self.schedule, self.stop)?;
            for (sample, &v) in samples.iter_mut().zip(exact.iter()) {
                *sample = v as f32;
                if !sample.is_finite() {
                    return Err("Phaser result exceeds audio sample range".into());
                }
            }
        }
        Ok(())
    }

    fn media(&self, source: &Path, staged: &Path, format: AudioFormat) -> R<(Vec<Value>, bool)> {
        let (_, footprint) = crate::conversion_resources::audio_footprint(source);
        let mut lease = self.reserve(footprint)?;
        let (mut program, defaults) = audio_io::read_media_container_order(source)?;
        check(self.stop)?;
        self.validate_tracks(program.audio.len())?;
        if program.has_video() && !format.supports_video() {
            return Err("Choose a video output to keep the picture track".into());
        }
        let bytes = program.audio.iter().try_fold(footprint, |sum, track| {
            sum.checked_add((track.samples.len() as u64).saturating_mul(24))
                .ok_or("Audio buffer size overflow")
        })?;
        lease.resize(&self.policy, bytes)?;
        let mut tracks = Vec::new();
        for (index, track) in program.audio.iter_mut().enumerate() {
            if self.bitrate_kbps != 0 {
                format.validate_bitrate_kbps(self.bitrate_kbps, Some(track.channels), true)?;
            }
            if self.selected(index) {
                self.filter(track)?;
            }
            tracks.push(self.describe(
                index,
                track.sample_rate,
                track.channels,
                track.frames() as u64,
            ));
        }
        check(self.stop)?;
        // A dry elementary stream must not acquire another lossy encode,
        // another encoder delay, or another padded last frame. Verify the
        // packet type before publication and leave non-playback tags out.
        if self.config.mix == 0.0
            && self.bitrate_kbps == 0
            && AudioFormat::from_path(source) == Some(format)
            && matches!(
                format,
                AudioFormat::Mp2 | AudioFormat::Mp3 | AudioFormat::Aac | AudioFormat::Ac3
            )
        {
            drop(program);
            let raw = crate::conversion_resources::read(source)?;
            let mut audio = &raw[crate::footage::skip_id3v2_prefix(&raw)..];
            if audio.len() >= 128 && audio[audio.len() - 128..].starts_with(b"TAG") {
                audio = &audio[..audio.len() - 128];
            }
            check(self.stop)?;
            fs::write(staged, audio).msg()?;
            drop(raw);
            audio_io::verify_output_file(staged, format, false, 1)?;
            return Ok((tracks, false));
        }
        let receipt = audio_io::write_media_preserving_order(
            staged,
            &program,
            &defaults,
            None,
            self.bitrate_kbps,
        )?;
        Ok((tracks, receipt.video_preserved))
    }

    fn describe(&self, index: usize, rate: u32, channels: usize, frames: u64) -> Value {
        json!({"track":index,"sample_rate":rate,"channels":channels,"frames":frames,
            "processed":self.selected(index) && self.config.mix != 0.0})
    }

    fn movie(&self, source: &Path, staged: &Path, format: AudioFormat) -> R<(Vec<Value>, bool)> {
        let tracks = mp4::read_tracks_budgeted(source, self.policy.mode.is_yolo())?;
        let tracks = tracks.tracks();
        let video = tracks.iter().any(mp4::Mp4Track::is_video);
        if video && !format.supports_video() {
            return Err("Choose a video output to keep the picture track".into());
        }
        if self.bitrate_kbps != 0 {
            return Err("Movie soundtrack edits are lossless. Leave bitrate_kbps at zero".into());
        }
        let brand = match format {
            AudioFormat::Mov => mp4::Mp4Brand::QuickTime,
            AudioFormat::Alac | AudioFormat::M4a => mp4::Mp4Brand::M4a,
            _ => mp4::Mp4Brand::Isom,
        };
        let audio: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        self.validate_tracks(audio.len())?;
        if format == AudioFormat::Alac && audio.iter().any(|t| t.codec != "alac") {
            // An explicit codec conversion also applies to dry or PCM tracks.
            return self.media(source, staged, format);
        }
        let mut info = Vec::new();
        let mut file = File::open(source).msg()?;
        let output = File::create_new(staged).msg()?;
        mp4::sample_edits::soundtracks::write(
            source,
            output,
            brand,
            tracks,
            || check(self.stop),
            |index, store| {
                let t = audio[index];
                let rate = t.sample_rate;
                let frames = (u128::from(t.duration_ticks) * u128::from(rate))
                    .div_ceil(u128::from(t.timescale.max(1)));
                let frames = u64::try_from(frames).map_err(|_| "Track length overflow")?;
                info.push(self.describe(index, rate, usize::from(t.channels), frames));
                if !self.selected(index) {
                    return Ok(false);
                }
                if self.config.mix == 0.0 {
                    self.processor(rate, usize::from(t.channels), None)?;
                    return Ok(false);
                }
                let size = frames
                    .checked_mul(u64::from(t.channels))
                    .and_then(|n| n.checked_mul(24))
                    .ok_or("Movie audio size overflow")?;
                let _pcm = self.reserve(size)?;
                let mut track = audio_io::decode_movie_audio(source, &mut file, vec![t])?
                    .pop()
                    .ok_or("Missing decoded audio track")?;
                // AAC decodes a full access unit even if its final samples
                // are padding. Use the sample table, never the presentation
                // edit list, to identify an explicitly shortened final unit.
                if t.codec == "mp4a"
                    && rate == t.timescale
                    && t.sample_durations.len() == t.sizes.len()
                    && t.sample_durations
                        .split_last()
                        .is_some_and(|(&tail, rest)| {
                            (1..1024).contains(&tail) && rest.iter().all(|&n| n == 1024)
                        })
                    && Some(track.frames()) == t.sizes.len().checked_mul(1024)
                {
                    track.samples.truncate(frames as usize * track.channels);
                }
                self.filter(&mut track)?;
                store(
                    &track.samples,
                    track.source_f64_samples.as_deref(),
                    track.sample_rate,
                    track.channels,
                )?;
                Ok(true)
            },
        )?;
        check(self.stop)?;
        let written = mp4::read_tracks(staged)?;
        if written.len() != tracks.len()
            || written.iter().zip(tracks).any(|(a, b)| {
                a.handler != b.handler
                    || a.duration_ticks != b.duration_ticks
                    || a.timescale != b.timescale
                    || a.media_start != b.media_start
                    || a.edit_delay_ticks != b.edit_delay_ticks
                    || a.sample_rate != b.sample_rate
                    || a.channels != b.channels
                    || a.width != b.width
                    || a.height != b.height
            })
        {
            return Err("Movie playback layout or timing changed during export".into());
        }
        Ok((info, video))
    }
}

// An exclusive sibling directory keeps the encoder's path private and on
// the destination filesystem. Only one atomic operation publishes the file.
struct Staging(PathBuf);

impl Staging {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output.parent().ok_or("Missing output directory")?;
        fs::create_dir_all(parent).msg()?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".phaser-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&dir) {
                Ok(()) => {
                    return Ok(Self(
                        dir.join(output.file_name().ok_or("Missing output filename")?),
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn publish(&self, output: &Path, overwrite: bool, stop: &AtomicBool) -> R<()> {
        File::options()
            .write(true)
            .open(&self.0)
            .msg()?
            .sync_all()
            .msg()?;
        check(stop)?;
        if overwrite {
            fs::rename(&self.0, output).msg()
        } else {
            fs::hard_link(&self.0, output).msg()
        }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

pub fn operation(x: &Value, stop: &AtomicBool) -> R<Value> {
    check(stop)?;
    let config = Config::read(x)?;
    let path = |key: &str| -> R<&Path> {
        let path = Path::new(
            x[key]
                .as_str()
                .filter(|p| !p.trim().is_empty())
                .ok_or_else(|| format!("Provide {key}"))?,
        );
        audio_io::refuse_parent_dir_segments(path, key)?;
        Ok(path)
    };
    let source = path("source")?;
    let output = path("output")?;
    let format = AudioFormat::resolve_output(output, None)?;
    let bitrate_kbps =
        u32::try_from(count(x, "bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?;
    if bitrate_kbps != 0 && !format.uses_lossy_bitrate() {
        return Err("Lossless output does not accept bitrate_kbps".into());
    }
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err("Source must be a media file".into());
    }
    if let Ok(existing) = output.symlink_metadata() {
        if !overwrite || !existing.is_file() {
            return Err(format!("Output already exists: {}", output.display()));
        }
        if source.canonicalize().msg()? == output.canonicalize().msg()? {
            return Err("Output must differ from source".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (metadata.dev(), metadata.ino()) == (existing.dev(), existing.ino()) {
                return Err("Output aliases the source".into());
            }
        }
    }
    let mut head = [0u8; 12];
    File::open(source)
        .msg()?
        .read_exact(&mut head)
        .map_err(|e| format!("Truncated source: {e}"))?;
    let mut budget = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"]
        .as_str()
        .and_then(ResourceMode::parse_strict)
    {
        budget.mode = mode;
    }
    let _local = memory_budget::enter_local_config(budget);
    let policy = budget.to_policy(memory_budget::measure_system());
    let limits = policy.runtime_limits();
    let requested = count(x, "workers")?;
    let workers = match requested {
        0 if budget.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes,
        n => n,
    };
    let mut schedule = ConversionSchedule::new(workers, limits.io_chunk_bytes);
    schedule.memory_bytes = policy.system_ceiling();
    let job = Render {
        config,
        policy,
        schedule,
        stop,
        track: x.get("track").map(|_| count(x, "track")).transpose()?,
        bitrate_kbps,
    };
    let workspace = workers
        .checked_mul(512)
        .and_then(|n| n.checked_add(limits.io_chunk_bytes))
        .ok_or("Worker workspace exceeds addressable memory")?;
    let _workspace = job.reserve(workspace as u64)?;
    let stage = Staging::new(output)?;
    let wave = matches!(&head[..4], b"RIFF" | b"RF64") && &head[8..] == b"WAVE";
    let movie = matches!(
        &head[4..8],
        b"ftyp" | b"moov" | b"wide" | b"mdat" | b"free" | b"skip"
    );
    let (tracks, video) = job.schedule.run(|| {
        if wave && format == AudioFormat::Wav {
            job.validate_tracks(1)?;
            Ok((vec![wave::render(&job, source, &stage.0)?], false))
        } else if head[..4] == [0x1a, 0x45, 0xdf, 0xa3] && format == AudioFormat::Mkv {
            job.matroska(source, &stage.0)
        } else if movie
            && matches!(
                format,
                AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac
            )
        {
            job.movie(source, &stage.0, format)
        } else {
            job.media(source, &stage.0, format)
        }
    })?;
    let response = json!({
        "source":source, "output":output, "format":format.extension(), "video_preserved":video,
        "audio_tracks":tracks.len(), "tracks":tracks,
        "stages":config.stages,"rate_hz":config.rate_hz,"depth":config.depth,
        "center_hz":config.center_hz,"feedback":config.feedback,
        "stereo_phase_deg":config.stereo_phase_deg,"mix":config.mix,
        "requested_workers":requested,"workers":workers,"workers_used":job.schedule.observed_workers(),
        "resource_mode":budget.mode.key(), "bitrate_kbps":bitrate_kbps
    });
    stage.publish(output, overwrite, stop)?;
    Ok(response)
}
