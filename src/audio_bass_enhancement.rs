//! File-backed bass enhancement and monitor playback. The same signal path
//! serves the Operations panel, the command line and cancellable RPC calls.

mod dsp;
mod movies;
mod pcm;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::conversion_resources::{self, Job, Profile};
use crate::media_pipeline::mp4;
use crate::memory_budget::{self, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_os_ffi::audio_out::AudioOutputSink;
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

type R<T> = Result<T, String>;

pub(crate) fn arguments(args: &[String]) -> R<String> {
    let mut fields = Map::new();
    let mut args = args.iter().peekable();
    for key in ["source", "output"] {
        if args.peek().is_some_and(|s| !s.starts_with("--")) {
            fields.insert(key.into(), json!(args.next().unwrap()));
        }
    }
    while let Some(flag) = args.next() {
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected an option, got {flag}"))?
            .replace('-', "_");
        let raw = args
            .next()
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        let value = match key.as_str() {
            "source" | "output" | "action" | "resource_mode" => json!(raw),
            "gain_db" | "cutoff_hz" | "harmonics" | "original_bass" | "output_db" => {
                let number = raw
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("Invalid number for {flag}"))?;
                json!(number)
            }
            _ => serde_json::from_str(raw).map_err(|_| format!("Invalid value for {flag}"))?,
        };
        if fields.insert(key, value).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
    }
    Ok(Value::Object(fields).to_string())
}

fn amplitude(db: f64, field: &str) -> R<f64> {
    let value = 10f64.powf(db / 20.0);
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{field} is outside the representable gain range"))
    }
}

pub(crate) fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for key in ["overwrite", "track", "hardware"] {
        if fields.contains_key(key) {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
    }
    for key in ["gain_db", "output_db"] {
        if let Some(db) = fields.get(key).and_then(Value::as_f64) {
            amplitude(db, key)?;
        }
    }
    Ok(())
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err("Bass enhancement cancelled".into())
    } else {
        Ok(())
    }
}

fn path<'a>(fields: &'a Value, name: &str) -> R<&'a Path> {
    let value = fields[name]
        .as_str()
        .filter(|p| !p.trim().is_empty() && !p.contains('\0'))
        .ok_or_else(|| format!("Provide a {name} path"))?;
    let path = Path::new(value);
    audio_io::refuse_parent_dir_segments(path, name)?;
    Ok(path)
}

fn check_output(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    match output.symlink_metadata() {
        Ok(meta) if !meta.is_file() => Err("The output must be a regular file".into()),
        Ok(_) if disc_os_ffi::fs::same_file_identity(source, output) => {
            Err("The output would replace the source".into())
        }
        Ok(_) if !overwrite => Err(format!("Output already exists: {}", output.display())),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect output: {e}")),
    }
}

// Reserve a private same-filesystem staging directory. No public name is
// modified until encoding, verification and the last cancellation poll finish.
struct Stage(PathBuf);

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = output.file_name().ok_or("Missing output file name")?;
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".bass-{}-{id}", std::process::id()));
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

    fn publish(
        &self,
        source: &Path,
        output: &Path,
        overwrite: bool,
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        File::options()
            .write(true)
            .open(&self.0)
            .and_then(|f| f.sync_all())
            .map_err(|e| format!("Cannot finish output: {e}"))?;
        check_output(source, output, overwrite)?;
        check_cancel(cancel)?;
        if overwrite {
            fs::rename(&self.0, output).map_err(|e| format!("Cannot replace output: {e}"))
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&self.0, output).map_err(|e| e.to_string())
        }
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

struct Render<'a> {
    settings: dsp::Settings,
    track: Option<usize>,
    preview: bool,
    hardware: bool,
    bitrate: u32,
    cancel: Option<&'a AtomicBool>,
    job: &'a Job,
    resident: u64,
    reports: Vec<Value>,
    video: bool,
    tracks: usize,
}

impl Render<'_> {
    fn selected(&self, index: usize) -> bool {
        self.track.is_none_or(|n| n == index)
    }

    fn process(&mut self, index: usize, samples: &mut [f64], channels: usize, rate: u32) -> R<()> {
        let stats = dsp::process(
            samples,
            channels,
            rate,
            self.settings,
            self.job,
            self.resident,
            self.cancel,
        )?;
        let mut report = json!({
            "track":index, "channels":channels, "sample_rate":rate, "frames":samples.len()/channels,
            "input_peak":stats.before, "output_peak":stats.after,
            "effect_scale":stats.effect_scale, "output_multiplier":stats.level,
        });
        if self.preview {
            let count = u16::try_from(channels).map_err(|_| "Too many channels for preview")?;
            let mut sink = AudioOutputSink::open(rate, self.hardware);
            // Pace playback at the source clock and keep cancellation responsive.
            let started = std::time::Instant::now();
            let mut frames = 0;
            for chunk in samples.chunks((rate as usize / 50).max(1) * channels) {
                check_cancel(self.cancel)?;
                let pcm: Vec<_> = chunk
                    .iter()
                    .map(|&v| (v * 32768.0).round() as i16)
                    .collect();
                sink.write_pcm_i16(&pcm, rate, count);
                frames += chunk.len() / channels;
                if sink.stats().hardware_active {
                    let until = std::time::Duration::from_secs_f64(frames as f64 / rate as f64);
                    std::thread::sleep(until.saturating_sub(started.elapsed()));
                }
            }
            let playback = sink.stats();
            report["preview"] = json!({"backend":playback.backend, "hardware_active":playback.hardware_active, "frames":playback.samples_written});
        }
        self.reports.push(report);
        check_cancel(self.cancel)
    }

    fn sound(&mut self, index: usize, track: &mut Soundtrack) -> R<()> {
        let mut samples = track
            .source_f64_samples
            .take()
            .unwrap_or_else(|| track.samples.iter().map(|&s| f64::from(s)).collect());
        self.process(index, &mut samples, track.channels, track.sample_rate)?;
        for (dst, &value) in track.samples.iter_mut().zip(&samples) {
            *dst = value as f32;
            if !dst.is_finite() {
                return Err("Audio exceeds output precision".into());
            }
        }
        if track.source_pcm_bits == Some(64) {
            track.source_f64_samples = Some(samples);
        }
        Ok(())
    }

    fn check_tracks(&mut self, count: usize) -> R<()> {
        if count == 0 {
            return Err("Source contains no audio tracks".into());
        }
        if let Some(index) = self.track {
            if index >= count {
                return Err(format!(
                    "Audio track {index} does not exist ({count} tracks)"
                ));
            }
        }
        self.tracks = count;
        Ok(())
    }

    fn run(
        &mut self,
        source: &Path,
        dest: Option<&Path>,
        header: &[u8; 12],
        movie: Option<&[mp4::Mp4Track]>,
    ) -> R<()> {
        let avi = header.starts_with(b"RIFF") && &header[8..] == b"AVI ";
        if avi {
            return self.avi(source, dest);
        }
        let fmt = dest
            .map(|p| AudioFormat::resolve_output(p, None))
            .transpose()?;
        if self.bitrate != 0 {
            fmt.ok_or("bitrate_kbps requires a rendered output")?
                .validate_bitrate_kbps(self.bitrate, None, true)?;
        }
        if matches!(&header[..4], b"RIFF" | b"RF64")
            && &header[8..] == b"WAVE"
            && matches!(fmt, None | Some(AudioFormat::Wav))
        {
            return self.wave(source, dest);
        }
        if let Some(tracks) = movie {
            if tracks.iter().any(|t| t.is_video())
                || matches!(
                    fmt,
                    None | Some(
                        AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac
                    )
                )
            {
                return self.movie(source, dest, fmt, tracks);
            }
        }
        if header.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
            let meta = crate::media_pipeline::mkv::read_mkv_metadata(source)?;
            if meta.tracks.iter().any(|t| t.track_type == 1)
                || matches!(fmt, None | Some(AudioFormat::Mkv))
            {
                return self.matroska(source, dest, fmt, meta);
            }
        }
        let (mut program, defaults) = audio_io::read_media_container_order(source)?;
        if program.has_video() {
            return Err(
                "Choose a movie with a supported soundtrack container (MP4, MOV, MKV or PCM AVI)"
                    .into(),
            );
        }
        self.check_tracks(program.audio.len())?;
        self.resident = self.resident.max(
            program
                .audio
                .iter()
                .map(|t| t.samples.len() as u64 * 24)
                .sum(),
        );
        self.job.ensure(self.resident)?;
        for (index, sound) in program.audio.iter_mut().enumerate() {
            if self.selected(index) {
                if self.bitrate != 0 {
                    fmt.unwrap()
                        .validate_bitrate_kbps(self.bitrate, Some(sound.channels), true)?;
                }
                self.sound(index, sound)?;
            }
        }
        if let Some(path) = dest {
            audio_io::write_media_preserving_order(path, &program, &defaults, None, self.bitrate)?;
        }
        Ok(())
    }
}

pub(crate) fn operation(fields: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancel(cancel)?;
    let source = path(fields, "source")?;
    let preview = fields["action"] == "preview";
    let overwrite = fields["overwrite"].as_bool().unwrap_or(false);
    let output = if preview {
        if fields.get("output").is_some() || overwrite {
            return Err("Preview does not write an output".into());
        }
        None
    } else {
        let output = path(fields, "output")?;
        check_output(source, output, overwrite)?;
        Some(output)
    };
    let mut header = [0u8; 12];
    let mut input =
        File::open(source).map_err(|e| format!("Cannot open source {}: {e}", source.display()))?;
    if !input.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("Expected a regular source file".into());
    }
    input
        .read_exact(&mut header)
        .map_err(|e| format!("Invalid or truncated source: {e}"))?;

    let number = |key: &str| fields[key].as_f64().ok_or_else(|| format!("Invalid {key}"));
    let settings = dsp::Settings {
        gain: amplitude(number("gain_db")?, "gain_db")?,
        cutoff: number("cutoff_hz")?,
        harmonics: number("harmonics")?,
        original: number("original_bass")?,
        level: amplitude(number("output_db")?, "output_db")?,
        protect: fields["protect_peaks"]
            .as_bool()
            .ok_or("Invalid protect_peaks")?,
    };
    let count = |key: &str| {
        fields
            .get(key)
            .map(|v| {
                v.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| format!("Invalid {key}"))
            })
            .transpose()
    };
    let requested = count("workers")?.unwrap_or_default();
    let workers = if requested == 0 {
        memory_budget::host_cpu_cores()
    } else {
        requested
    };
    let track = count("track")?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let mut config = memory_budget::effective_config();
    if fields["resource_mode"] != "auto" {
        config.mode = fields["resource_mode"]
            .as_str()
            .and_then(ResourceMode::parse_strict)
            .ok_or("Invalid resource_mode")?;
    }
    let _local = memory_budget::enter_local_config(config);
    let policy = config.to_policy(memory_budget::measure_system());
    let mut profile = Profile::from_policy(policy);
    profile.workers = workers;
    let (bytes, mut resident) = conversion_resources::audio_footprint(source);
    let movie = matches!(
        &header[4..8],
        b"ftyp" | b"moov" | b"free" | b"wide" | b"mdat" | b"skip"
    )
    .then(|| mp4::read_tracks(source))
    .transpose()?;
    if let Some(tracks) = movie.as_ref() {
        // Pictures are copied one packet at a time, never decoded into RAM.
        resident = tracks.iter().fold(0u64, |total, t| {
            let pcm = if t.is_audio() {
                t.duration_ticks.saturating_mul(u64::from(t.sample_rate))
                    / u64::from(t.timescale.max(1))
            } else {
                0
            };
            total
                .saturating_add((t.sizes.len() as u64).saturating_mul(64))
                .saturating_add(pcm.saturating_mul(u64::from(t.channels)).saturating_mul(24))
                .saturating_add(u64::from(*t.sizes.iter().max().unwrap_or(&0)) * 4)
        });
    }
    if (workers as u64)
        .checked_mul(512 << 10)
        .is_none_or(|w| policy.capacity.system_total > 0 && w > policy.capacity.system_total)
    {
        return Err("Insufficient host memory for the requested workers".into());
    }
    let job = profile.admit(resident, workers, bytes)?;
    if job.schedule.workers != workers {
        return Err("Insufficient memory for the requested workers".into());
    }
    let mut render = Render {
        settings,
        track,
        preview,
        hardware: fields["hardware"].as_bool().unwrap_or(true),
        bitrate: u32::try_from(count("bitrate_kbps")?.unwrap_or(0))
            .map_err(|_| "Invalid bitrate_kbps")?,
        job: &job,
        resident,
        cancel,
        reports: Vec::new(),
        video: false,
        tracks: 0,
    };
    let stage = output.map(Stage::new).transpose()?;
    job.schedule.run(|| {
        render.run(
            source,
            stage.as_ref().map(|s| s.0.as_path()),
            &header,
            movie.as_deref(),
        )
    })?;
    check_cancel(cancel)?;
    let mut response = fields.clone();
    response["action"] = json!(if preview { "preview" } else { "render" });
    response["workers_requested"] = json!(requested);
    response["workers"] = json!(workers);
    response["workers_used"] = json!(job.schedule.observed_workers());
    response["resource_mode"] = json!(config.mode.key());
    response["audio_tracks"] = json!(render.tracks);
    response["tracks"] = Value::Array(render.reports);
    response["video_preserved"] = json!(render.video && !preview);
    if let (Some(stage), Some(output)) = (stage, output) {
        stage.publish(source, output, overwrite, cancel)?;
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const RATE: usize = 24_000;

    fn signal(f: f64, i: usize) -> f64 {
        (TAU * f * i as f64 / RATE as f64).sin()
    }

    fn component(samples: &[f64], f: f64) -> f64 {
        let middle = RATE / 4..3 * RATE / 4;
        let (mut re, mut im) = (0.0, 0.0);
        for i in middle.clone() {
            let phase = TAU * f * i as f64 / RATE as f64;
            re += samples[i] * phase.cos();
            im += samples[i] * phase.sin();
        }
        2.0 * re.hypot(im) / middle.len() as f64
    }

    fn settings() -> dsp::Settings {
        dsp::Settings {
            gain: 2.0,
            cutoff: 180.0,
            original: 1.0,
            harmonics: 0.0,
            level: 1.0,
            protect: true,
        }
    }

    fn process(
        input: &mut [f64],
        channels: usize,
        settings: dsp::Settings,
        workers: usize,
    ) -> R<dsp::Measurement> {
        let mut profile = Profile::from_policy(memory_budget::shared_system_policy());
        profile.workers = workers;
        let job = profile.admit(0, workers, 0)?;
        let stats = dsp::process(input, channels, RATE as u32, settings, &job, 0, None)?;
        assert_eq!(job.schedule.observed_workers(), workers);
        Ok(stats)
    }

    #[test]
    fn gain_cutoff_blend_and_trim_leave_the_complement_aligned() {
        let input: Vec<_> = (0..RATE)
            .map(|i| 0.1 * signal(48.0, i) + 0.06 * signal(240.0, i) + 0.11 * signal(4320.0, i))
            .collect();
        for (cutoff, original, level, low, mid) in [
            (180.0, 1.0, 1.0, 0.2, 0.06),
            (360.0, 1.0, 1.0, 0.2, 0.12),
            (180.0, 0.25, 1.0, 0.05, 0.06),
            (180.0, 0.0, 0.5, 0.0, 0.06),
        ] {
            let mut output = input.clone();
            process(
                &mut output,
                1,
                dsp::Settings {
                    cutoff,
                    original,
                    level,
                    ..settings()
                },
                3,
            )
            .unwrap();
            for (i, &v) in output.iter().enumerate().take(3 * RATE / 4).skip(RATE / 4) {
                let expected = level
                    * (low * signal(48.0, i) + mid * signal(240.0, i) + 0.11 * signal(4320.0, i));
                assert!((v - expected).abs() < 0.0001, "{i} {v} vs {expected}");
            }
        }
    }

    #[test]
    fn missing_fundamental_has_in_band_harmonics_only() {
        for (fundamental, cutoff) in [(48.0, 200.0), (48.0, 132.0), (120.0, 180.0)] {
            let mut audio: Vec<_> = (0..RATE).map(|i| 0.15 * signal(fundamental, i)).collect();
            process(
                &mut audio,
                1,
                dsp::Settings {
                    original: 0.0,
                    harmonics: 1.0,
                    cutoff,
                    ..settings()
                },
                2,
            )
            .unwrap();
            assert!(component(&audio, fundamental) < 0.0001);
            for (order, strength) in [(2.0, 0.1), (3.0, 0.05)] {
                let freq = fundamental * order;
                let actual = component(&audio, freq);
                let expected = if freq > cutoff { 0.0 } else { strength };
                assert!(
                    (actual - expected).abs() < 0.0002,
                    "{freq} Hz at {cutoff}: {actual} vs {expected}"
                );
            }
            assert!(component(&audio, 0.0) < 0.0001);
        }
    }

    #[test]
    fn mono_and_multichannel_reduction_is_worker_independent() {
        for channels in [1, 6] {
            let cfg = dsp::Settings {
                harmonics: 0.3,
                ..settings()
            };
            let mut audio: Vec<_> = (0..channels * (RATE / 2 + 7))
                .map(|i| {
                    if i % channels == 0 {
                        0.2 * signal(52.0, i / channels)
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut parallel = audio.clone();
            process(&mut audio, channels, cfg, 1).unwrap();
            process(&mut parallel, channels, cfg, 5).unwrap();
            assert_eq!(parallel, audio);
            assert!(audio
                .chunks_exact(channels)
                .all(|frame| frame[1..].iter().all(|v| *v == 0.0)));
        }
    }

    #[test]
    fn peak_protection_uses_one_bass_scale_without_ducking_treble() {
        let mut audio: Vec<_> = (0..RATE)
            .map(|i| 0.8 * signal(48.0, i) + 0.1 * signal(2400.0, i))
            .collect();
        let stats = process(&mut audio, 1, settings(), 3).unwrap();
        assert!(stats.effect_scale > 0.0 && stats.effect_scale < 1.0);
        assert!(stats.after <= 1.0 + f64::EPSILON);
        assert!((component(&audio, 2400.0) - 0.1).abs() < 0.00001);
    }

    #[test]
    fn tiny_sources_silence_neutral_and_invalid_levels() {
        for n in [1, 2, 3, 7, 64, 1001] {
            let mut silent = vec![0.0; n];
            process(
                &mut silent,
                1,
                dsp::Settings {
                    harmonics: 1.0,
                    ..settings()
                },
                1,
            )
            .unwrap();
            assert_eq!(silent, vec![0.0; n]);
        }
        let mut exact = [0.12345678901234, -0.01, 0.99];
        let input = exact;
        process(
            &mut exact,
            1,
            dsp::Settings {
                gain: 1.0,
                ..settings()
            },
            1,
        )
        .unwrap();
        assert_eq!(exact, input);
        assert!(amplitude(1.0e20, "output_db").is_err());
        assert!(process(&mut [f64::NAN], 1, settings(), 1).is_err());
        assert!(process(
            &mut exact,
            1,
            dsp::Settings {
                cutoff: 12000.0,
                ..settings()
            },
            1
        )
        .is_err());
    }

    #[test]
    fn avi_pcm_preserves_picture_and_all_bytes_outside_selected_audio() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bass-avi");
        let source = data.path.join("source.avi");
        let dest = data.path.join("soundtrack.avi");
        let pictures = (0..25)
            .map(|i| vec![32 + i * 6; 16 * 16 * 3])
            .collect::<Vec<_>>();
        let tone = Soundtrack::new(
            RATE as u32,
            1,
            (0..RATE).map(|i| (0.1 * signal(48.0, i)) as f32).collect(),
        );
        crate::legacy_footage::write_avi(
            &source,
            16,
            16,
            (25, 1),
            crate::legacy_footage::AviVideoCodec::Rgb24,
            &pictures,
            &[(&tone, 24), (&tone, 16)],
        )
        .unwrap();
        let report = crate::engine_cli::operation_cancellable(
            "audio_bass_enhancement",
            &json!({"source":source, "output":dest, "track":0, "gain_db":6.020599913279624,"harmonics":0, "workers":3}).to_string(),
            &AtomicBool::new(false)
        ).unwrap();
        assert_eq!(report["tracks"][0]["frames"], RATE);
        assert_eq!(report["video_preserved"], true);
        let mut expected = fs::read(&source).unwrap();
        let actual = fs::read(&dest).unwrap();
        for span in &crate::legacy_footage::avi_audio_chunks(&source).unwrap().1[0].chunks {
            expected[span.clone()].copy_from_slice(&actual[span.clone()]);
        }
        assert_eq!(expected, actual);
        let decoded = crate::footage::read(&dest).unwrap();
        assert_eq!(decoded.frames.len(), 25);
        assert_eq!(decoded.fps, (25, 1));
        assert_eq!(decoded.audio.len(), 2);
        for (track, expected) in decoded.audio.iter().zip([0.2, 0.1]) {
            let samples: Vec<_> = track.samples.iter().map(|&v| f64::from(v)).collect();
            assert!((component(&samples, 48.) - expected).abs() < 0.0001);
        }
    }

    #[test]
    fn cancellation_and_competing_writer_at_publication_preserve_the_destination() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bass-publication");
        let source = data.path.join("source.wav");
        let output = data.path.join("output.wav");
        fs::write(&source, b"original").unwrap();
        let stage = Stage::new(&output).unwrap();
        fs::write(&stage.0, b"new").unwrap();
        fs::write(&output, b"keep").unwrap();
        let stop = AtomicBool::new(true);
        let err = stage
            .publish(&source, &output, true, Some(&stop))
            .unwrap_err();
        assert!(err.contains("cancelled"));
        assert_eq!(fs::read(&output).unwrap(), b"keep");
        assert!(stage.publish(&source, &output, false, None).is_err());
        drop(stage);
        assert_eq!(fs::read(&output).unwrap(), b"keep");
        assert_eq!(fs::read_dir(&data.path).unwrap().count(), 2);
        let err = crate::engine_cli::operation_cancellable(
            "audio_bass_enhancement",
            &json!({"source": source,"output":output,"overwrite":true}).to_string(),
            &stop,
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(fs::read(output).unwrap(), b"keep");
    }
}
