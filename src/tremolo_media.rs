//! File-backed tremolo. All entry points use the same resolved operation
//! fields, cancellation token and single-file publication boundary.

mod movie;
mod wave;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_tremolo::{Mode, Sample, Settings, Tremolo, Waveform};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

type R<T> = Result<T, String>;

struct Render<'a> {
    effect: Settings,
    track: Option<usize>,
    format: AudioFormat,
    bitrate: u32,
    workers: usize,
    buffer_frames: usize,
    io_bytes: usize,
    stop: &'a AtomicBool,
}

impl Render<'_> {
    fn check(&self) -> R<()> {
        if self.stop.load(Ordering::Acquire) {
            return Err("Cancelled".into());
        }
        Ok(())
    }

    fn check_tracks(&self, count: usize) -> R<()> {
        if count == 0 {
            return Err("Source has no audio tracks".into());
        }
        if let Some(index) = self.track {
            if index >= count {
                return Err(format!(
                    "Audio track {index} is missing ({count} tracks, indexed from 0)"
                ));
            }
        }
        Ok(())
    }

    fn selected(&self, index: usize) -> bool {
        self.track.is_none_or(|n| n == index)
    }

    fn block(&self, channels: usize) -> usize {
        if self.buffer_frames > 0 {
            self.buffer_frames
        } else {
            (self.io_bytes / channels / size_of::<f64>()).max(self.workers)
        }
    }

    fn samples<T: Sample + Default>(
        &self,
        effect: &mut Tremolo,
        src: &[T],
        channels: usize,
    ) -> R<(Vec<T>, usize)> {
        let width = effect.output_channels();
        let frames = src.len() / channels;
        if frames == 0 || src.len() % channels != 0 {
            return Err("Invalid audio sample count".into());
        }
        let mut dst = buffer(frames, width)?;
        let block = self.block(width).min(frames);
        let mut active = 0;
        for (input, output) in src
            .chunks(block * channels)
            .zip(dst.chunks_mut(block * width))
        {
            self.check()?;
            active = active.max(effect.process(input, output, self.workers, self.stop)?);
        }
        Ok((dst, active))
    }

    fn apply(&self, index: usize, track: &mut Soundtrack) -> R<Value> {
        self.check()?;
        let input_channels = track.channels;
        if input_channels == 0
            || track.samples.is_empty()
            || track.samples.len() % input_channels != 0
        {
            return Err(format!(
                "Audio track {index} has no complete audio or ends mid-frame"
            ));
        }
        let mut active = 0;
        if self.selected(index) {
            let mut effect = Tremolo::new(
                self.effect,
                track.sample_rate,
                input_channels,
                track.channel_mask.unwrap_or(0),
            )?;
            if let Some(exact) = track.source_f64_samples.take() {
                let (samples, workers) = self.samples(&mut effect, &exact, input_channels)?;
                active = workers;
                track.samples = samples.iter().map(|&v| v as f32).collect();
                track.source_f64_samples = Some(samples);
            } else {
                (track.samples, active) =
                    self.samples(&mut effect, &track.samples, input_channels)?;
            }
            track.channels = effect.output_channels();
            if track.channels != input_channels {
                track.channel_mask = Some(3);
            }
        }
        Ok(json!({
            "track": index, "selected": self.selected(index), "sample_rate": track.sample_rate,
            "input_channels": input_channels, "channels": track.channels, "frames": track.frames(),
            "workers_used": active, "name": track.name, "language": String::from_utf8_lossy(&track.language)
        }))
    }

    fn matroska(&self, path: &Path, stage: &Path) -> R<(Vec<Value>, bool)> {
        use crate::legacy_footage::matroska_audio;
        use crate::media_pipeline::mkv::read_mkv_metadata;
        let meta = read_mkv_metadata(path)?;
        let audio = meta.tracks.iter().filter(|t| t.track_type == 2);
        self.check_tracks(audio.clone().count())?;
        let video = meta.tracks.iter().any(|t| t.track_type == 1);
        let mut report = Vec::new();
        let mut replacements = std::collections::BTreeMap::new();
        let mut leases = Vec::new();
        for (index, t) in audio.enumerate() {
            self.check()?;
            if !self.selected(index) {
                report.push(json!({"track":index, "selected":false, "workers_used":0,
                    "sample_rate":t.sample_rate,"input_channels":t.channels,"channels":t.channels,
                    "name":t.name,"language":String::from_utf8_lossy(&t.language)}));
                continue;
            }
            let estimate = meta
                .duration_ms
                .saturating_mul(u64::from(t.sample_rate))
                .saturating_mul(u64::from(t.channels.max(2)))
                .saturating_mul(32)
                / 1000;
            let mut lease = BudgetLease::reserve("audio_tremolo.matroska", estimate, false)?;
            let mut blocks = matroska_audio::decode(path, index, &|| self.check())?;
            let bytes = (blocks.sound.samples.len() as u64).saturating_mul(32);
            lease.resize("audio_tremolo.matroska", bytes, false)?;
            report.push(self.apply(index, &mut blocks.sound)?);
            if !self.effect.bypass() {
                replacements.insert(t.track_number, blocks);
                leases.push(lease);
            }
        }
        matroska_audio::remux(path, stage, &mut replacements, &|| self.check())?;
        let dest = read_mkv_metadata(stage)?;
        if dest.duration_ms != meta.duration_ms
            || dest.timestamp_scale != meta.timestamp_scale
            || dest.tracks.len() != meta.tracks.len()
            || dest.tracks.iter().zip(&meta.tracks).any(|(a, b)| {
                a.track_number != b.track_number
                    || a.track_type != b.track_type
                    || a.width != b.width
                    || a.height != b.height
                    || a.language != b.language
                    || a.name != b.name
                    || a.sample_rate != b.sample_rate
                    || a.channels as usize
                        != replacements
                            .get(&b.track_number)
                            .map_or(b.channels as usize, |r| r.sound.channels)
            })
        {
            return Err("Matroska stream layout or timing changed".into());
        }
        Ok((report, video))
    }

    fn media(&self, path: &Path, stage: &Path, head: &[u8]) -> R<(Vec<Value>, bool)> {
        self.format
            .validate_bitrate_kbps(self.bitrate, None, self.bitrate > 0)?;
        if head.len() >= 12
            && matches!(&head[..4], b"RIFF" | b"RF64")
            && &head[8..12] == b"WAVE"
            && self.format == AudioFormat::Wav
        {
            self.check_tracks(1)?;
            return Ok((vec![wave::render(self, path, stage)?], false));
        }
        let matroska = head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]);
        if matroska && self.format == AudioFormat::Mkv {
            return self.matroska(path, stage);
        }
        let iso = head.len() >= 8
            && matches!(
                &head[4..8],
                b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
            );
        if iso
            && matches!(
                self.format,
                AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac
            )
        {
            return movie::render(self, path, stage);
        }
        if iso
            && crate::media_pipeline::mp4::inspect_tracks_streaming(path)?
                .iter()
                .any(|t| t.is_video())
        {
            return Err("Use MOV or MP4 to keep all movie tracks and timing".into());
        }
        if matroska
            && crate::media_pipeline::mkv::read_mkv_metadata(path)?
                .tracks
                .iter()
                .any(|t| t.track_type == 1)
        {
            return Err("Use MKV to keep all movie tracks and timing".into());
        }

        let (_, estimate) = crate::conversion_resources::audio_footprint(path);
        let mut memory = BudgetLease::reserve("audio_tremolo", estimate, false)?;
        let (mut program, flags) = audio_io::read_media_container_order(path)?;
        self.check_tracks(program.audio.len())?;
        if program.has_video() && !self.format.supports_video() {
            return Err("Choose a video output to keep the source picture".into());
        }
        let pcm = program
            .audio
            .iter()
            .map(|a| a.samples.len() as u64)
            .fold(0u64, u64::saturating_add);
        memory.resize("audio_tremolo", estimate.max(pcm.saturating_mul(32)), false)?;
        let mut tracks = Vec::new();
        for (index, track) in program.audio.iter_mut().enumerate() {
            tracks.push(self.apply(index, track)?);
            self.format.validate_bitrate_kbps(
                self.bitrate,
                Some(track.channels),
                self.bitrate > 0,
            )?;
        }
        self.check()?;
        // A dry pass in the same elementary format must not go through a
        // second lossy encoding cycle. Verify the actual stream signature.
        if self.effect.bypass()
            && self.bitrate == 0
            && !program.has_video()
            && !iso
            && !matroska
            && AudioFormat::from_path(path) == Some(self.format)
        {
            audio_io::verify_output_file(path, self.format, false, tracks.len())?;
            self.check()?;
            let mut src = File::open(path).map_err(|e| e.to_string())?;
            let mut dst = File::create_new(stage).map_err(|e| e.to_string())?;
            loop {
                self.check()?;
                if std::io::copy(&mut (&mut src).take(self.io_bytes as u64), &mut dst)
                    .map_err(|e| e.to_string())?
                    < self.io_bytes as u64
                {
                    break;
                }
            }
            return Ok((tracks, false));
        }
        let written =
            audio_io::write_media_preserving_order(stage, &program, &flags, None, self.bitrate)?;
        if written.video_preserved != program.has_video() || written.audio_tracks != tracks.len() {
            return Err("Output did not retain the source streams".into());
        }
        Ok((tracks, written.video_preserved))
    }
}

fn buffer<T: Default + Clone>(frames: usize, width: usize) -> R<Vec<T>> {
    let len = frames
        .checked_mul(width)
        .ok_or("Audio buffer size overflow")?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Audio buffer: {e}"))?;
    data.resize(len, T::default());
    Ok(data)
}

// A private, exclusively created directory keeps the destination extension
// available for codec selection and isolates the writers' own scratch files.
struct Stage(PathBuf);
impl Stage {
    fn new(output: &Path) -> R<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = output.file_name().ok_or("Missing output file name")?;
        fs::create_dir_all(parent).map_err(|e| format!("Output directory: {e}"))?;
        loop {
            let serial = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".tremolo-{}-{serial}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir.join(name))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage output: {e}")),
            }
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(parent) = self.0.parent() {
            let _ = fs::remove_dir(parent);
        }
    }
}

fn destination(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    let meta = match output.symlink_metadata() {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("Cannot inspect output: {e}")),
    };
    if !meta.is_file() || !overwrite {
        return Err(format!(
            "Output already exists or is not a regular file: {}",
            output.display()
        ));
    }
    if disc_os_ffi::fs::same_file_identity(source, output) {
        return Err("Output must be separate from the source".into());
    }
    Ok(())
}

pub(crate) fn operation(x: &Value, stop: &AtomicBool) -> R<Value> {
    crate::engine_cli::sync_memory_budget_settings()?;
    let field = |key: &str| {
        x[key]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("Missing {key}"))
    };
    let number = |key: &str| x[key].as_f64().ok_or_else(|| format!("Invalid {key}"));
    let count = |key: &str| {
        x[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let source = Path::new(field("source")?);
    let output = Path::new(field("output")?);
    audio_io::refuse_parent_dir_segments(source, "source")?;
    audio_io::refuse_parent_dir_segments(output, "output")?;
    let format = AudioFormat::resolve_output(output, Some(field("format")?))?;
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    let mut config = memory_budget::shared_config();
    if field("resource_mode")? != "auto" {
        config.mode =
            ResourceMode::parse_strict(field("resource_mode")?).ok_or("Invalid resource_mode")?;
    }
    let _scope = memory_budget::enter_local_config(config);
    let policy = config.to_policy(memory_budget::measure_system());
    let limits = policy.runtime_limits();
    let workers = match count("workers")? {
        0 if config.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes,
        n => n,
    };
    let render = Render {
        effect: Settings {
            mode: match field("mode")? {
                "tremolo" => Mode::Tremolo,
                "auto_pan" => Mode::AutoPan,
                _ => return Err("Invalid mode".into()),
            },
            waveform: match field("waveform")? {
                "sine" => Waveform::Sine,
                "triangle" => Waveform::Triangle,
                "smoothed_square" => Waveform::SmoothedSquare,
                _ => return Err("Invalid waveform".into()),
            },
            rate_hz: number("rate_hz")?,
            depth: number("depth")?,
            phase_deg: number("phase_deg")?,
            stereo_offset_deg: number("stereo_offset_deg")?,
            mix: number("mix")?,
            square_smoothing: number("square_smoothing")?,
        },
        track: x.get("track").map(|_| count("track")).transpose()?,
        format,
        bitrate: u32::try_from(count("bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?,
        workers,
        buffer_frames: count("buffer_frames")?,
        io_bytes: limits.io_chunk_bytes,
        stop,
    };
    render.effect.validate()?;
    render.check()?;
    if !source.is_file() {
        return Err(format!(
            "Missing or invalid source file: {}",
            source.display()
        ));
    }
    let mut prefix = [0; 12];
    let mut file = File::open(source).map_err(|e| format!("Source: {e}"))?;
    let n = file.read(&mut prefix).map_err(|e| e.to_string())?;
    destination(source, output, overwrite)?;
    let stage = Stage::new(output)?;
    let mut schedule = ConversionSchedule::new(workers, limits.io_chunk_bytes);
    schedule.memory_bytes = policy.system_ceiling();
    let (tracks, video) = schedule.run(|| render.media(source, &stage.0, &prefix[..n]))?;
    render.check()?;
    let staged = File::options()
        .write(true)
        .open(&stage.0)
        .map_err(|e| e.to_string())?;
    staged
        .sync_all()
        .map_err(|e| format!("Output flush: {e}"))?;
    let bytes = staged.metadata().map_err(|e| e.to_string())?.len();
    drop(staged);
    if bytes == 0 {
        return Err("Empty audio output".into());
    }
    let mut result = x.clone();
    result["format"] = json!(format.extension());
    result["workers"] = json!(workers);
    result["resource_mode"] = json!(config.mode.key());
    result["video_preserved"] = json!(video);
    result["audio_tracks"] = json!(tracks.len());
    result["tracks"] = Value::Array(tracks);
    result["bytes"] = json!(bytes);
    destination(source, output, overwrite)?;
    render.check()?;
    // This is the commit point. No fallible work follows publication.
    if overwrite {
        fs::rename(&stage.0, output)
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output).or_else(|e| {
            if e.kind() == std::io::ErrorKind::Unsupported {
                fs::hard_link(&stage.0, output)
            } else {
                Err(e)
            }
        })
    }
    .map_err(|e| format!("Cannot publish output: {e}"))?;
    Ok(result)
}
