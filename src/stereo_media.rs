//! Stereo widening of a single audio track in physical container order.
//! All output paths remain private until encoding and verification finish.
mod iso;
mod pcm;

use crate::audio_io::{self, MediaProgram};
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_stereo_widening::{checkpoint, meter, render, Controls, Frame, Meter};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

type R<T> = Result<T, String>;

pub fn schema() -> Value {
    let gain = json!({"type":"number","minimum":0});
    let positive = json!({"type":"number","exclusiveMinimum":0});
    let count = json!({"type":"integer","minimum":0});
    let path = json!({"type":"string","minLength":1});
    json!({
        "type":"object", "additionalProperties":false, "required":["source"],
        "properties":{
            "action":{"type":"string","enum":["render","preview","mono"]},
            "source":path,"output":path,"track":count,
            "width":gain,"low_width":gain,"mid_width":gain,"high_width":gain,
            "low_crossover_hz":positive,"high_crossover_hz":positive,
            "bass_mono_hz":gain,"mix":{"type":"number","minimum":0,"maximum":1},
            "meter_window_ms":positive,"workers":count,
            "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "overwrite":{"type":"boolean"},"hardware":{"type":"boolean"}
        }
    })
}

fn controls(x: &Value) -> R<Controls> {
    let number = |key: &str| {
        x[key]
            .as_f64()
            .ok_or_else(|| format!("Expected a number for {key}"))
    };
    let settings = Controls {
        width: number("width")?,
        low_width: number("low_width")?,
        mid_width: number("mid_width")?,
        high_width: number("high_width")?,
        low_crossover_hz: number("low_crossover_hz")?,
        high_crossover_hz: number("high_crossover_hz")?,
        bass_mono_hz: number("bass_mono_hz")?,
        mix: number("mix")?,
        meter_window_ms: number("meter_window_ms")?,
    };
    settings.validate()?;
    Ok(settings)
}

pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let name = "audio_stereo_widening";
    crate::operation_contract::check(name, &Value::Object(values.clone()), true)?;
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == name)
        .ok_or("Missing stereo settings")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (k, v) in values {
        if merged.get(k).is_none() {
            return Err(format!(
                "Provide {k} with the operation, not as a saved default"
            ));
        }
        merged[k] = v.clone();
    }
    controls(&merged).map(|_| ())
}

fn path<'a>(x: &'a Value, key: &str) -> R<&'a Path> {
    let p = x[key]
        .as_str()
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| format!("Provide a {key} file"))?;
    let p = Path::new(p);
    audio_io::refuse_parent_dir_segments(p, key)?;
    Ok(p)
}

fn validate_destination(source: &Path, output: &Path, replace: bool) -> R<()> {
    crate::container_recording::reject_symlink_ancestors(output)?;
    if output.file_name().is_none() {
        return Err("Choose an output file".into());
    }
    match output.symlink_metadata() {
        Ok(meta) => {
            if !meta.is_file() {
                return Err("The output must be a regular file".into());
            }
            if !replace {
                return Err(format!("Output {} already exists", output.display()));
            }
            if source.canonicalize().map_err(io)? == output.canonicalize().map_err(io)? {
                return Err("The output must differ from the source".into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(io(e)),
    }
    Ok(())
}

fn io(err: std::io::Error) -> String {
    err.to_string()
}

struct Stage(PathBuf);
impl Stage {
    fn new(output: &Path) -> R<Self> {
        use std::hash::BuildHasher;
        if let Some(dir) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir).map_err(io)?;
        }
        let id = std::collections::hash_map::RandomState::new().hash_one(output);
        let dir = output.with_file_name(format!(".stereo-{id:016x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir).map_err(io)?;
        Ok(Self(
            dir.join(output.file_name().ok_or("Missing output name")?),
        ))
    }

    fn publish(self, source: &Path, output: &Path, replace: bool, cancel: &AtomicBool) -> R<u64> {
        let file = File::options().write(true).open(&self.0).map_err(io)?;
        let bytes = file.metadata().map_err(io)?.len();
        if bytes == 0 {
            return Err("Empty stereo output".into());
        }
        file.sync_all().map_err(io)?;
        drop(file);
        validate_destination(source, output, replace)?;
        checkpoint(cancel)?;
        if replace {
            fs::rename(&self.0, output).map_err(io)?;
        } else {
            crate::queue::publish(&self.0, output)?;
        }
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

fn copy_media(source: &Path, stage: &Path, cancel: &AtomicBool) -> R<File> {
    let mut src = File::open(source).map_err(io)?;
    let mut dest = File::create_new(stage).map_err(io)?;
    let mut buffer =
        vec![
            0;
            memory_budget::delivery_chunk_bytes(&memory_budget::shared_system_policy(), 1 << 20)
        ];
    loop {
        checkpoint(cancel)?;
        let n = src.read(&mut buffer).map_err(io)?;
        if n == 0 {
            break;
        }
        dest.write_all(&buffer[..n]).map_err(io)?;
    }
    Ok(dest)
}

fn preview(
    frames: &[Frame],
    rate: u32,
    mono: bool,
    hardware: bool,
    cancel: &AtomicBool,
) -> R<Value> {
    let mut sink = disc_os_ffi::audio_out::AudioOutputSink::open(rate, hardware);
    let mut samples = Vec::new();
    let start = std::time::Instant::now();
    let mut sent = 0;
    let live = sink.stats().hardware_active;
    for chunk in frames.chunks((rate as usize / 50).max(1)) {
        checkpoint(cancel)?;
        samples.clear();
        for &[l, r] in chunk {
            let pair = if mono { [(l + r) * 0.5; 2] } else { [l, r] };
            samples.extend(pair.map(|x| (x * 32768.0).round() as i16));
        }
        sink.write_pcm_i16(&samples, rate, 2);
        sent += chunk.len();
        if live {
            let deadline = std::time::Duration::from_secs_f64(sent as f64 / rate as f64);
            std::thread::sleep(deadline.saturating_sub(start.elapsed()));
        }
    }
    let stats = sink.stats();
    Ok(
        json!({"backend":stats.backend,"hardware_active":stats.hardware_active,
        "samples_written":stats.samples_written,"mono":mono}),
    )
}

fn readings(m: Meter, rate: u32) -> Value {
    json!({
        "correlation":m.correlation, "minimum_correlation":m.minimum_correlation,
        "minimum_at_seconds":m.minimum_frame.map(|i| i as f64 / f64::from(rate)),
        "negative_windows":m.negative_windows,"windows":m.windows,
        "mono_energy_fraction":m.mono_energy_fraction,"mid_rms":m.mid_rms,
        "side_rms":m.side_rms,"peak":m.peak
    })
}

enum Source {
    Pcm(pcm::Layout),
    Movie(iso::Movie),
    Matroska(crate::legacy_footage::matroska_sound::Sound),
    Encoded(MediaProgram, Vec<bool>),
}

struct Input {
    kind: Source,
    frames: Vec<Frame>,
    rate: u32,
    channels: usize,
    tracks: usize,
    video: bool,
    _lease: BudgetLease,
}

fn reserve(frames: usize, extra: u64) -> R<BudgetLease> {
    // Original and rendered pair, centered side, two crossover buffers.
    let bytes = (frames as u64)
        .checked_mul(7 * 8)
        .and_then(|n| n.checked_add(extra))
        .ok_or("Stereo working set overflow")?;
    BudgetLease::reserve(
        "stereo widening",
        bytes,
        memory_budget::effective_config().mode.is_yolo(),
    )
}

fn pairs(track: &crate::audio_mastering::Soundtrack) -> R<Vec<Frame>> {
    if track.channels < 2 || track.channel_mask.is_some_and(|mask| mask & 3 != 3) {
        return Err("Choose an audio track with front left and right channels".into());
    }
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(track.frames())
        .map_err(|e| e.to_string())?;
    if let Some(samples) = &track.source_f64_samples {
        frames.extend(samples.chunks_exact(track.channels).map(|f| [f[0], f[1]]));
    } else {
        frames.extend(
            track
                .samples
                .chunks_exact(track.channels)
                .map(|f| [f[0] as f64, f[1] as f64]),
        );
    }
    Ok(frames)
}

fn load(source: &Path, output: Option<&Path>, index: usize, cancel: &AtomicBool) -> R<Input> {
    let mut file =
        File::open(source).map_err(|e| format!("Cannot open source {}: {e}", source.display()))?;
    let mut head = [0; 12];
    file.read_exact(&mut head)
        .map_err(|e| format!("Invalid source {}: {e}", source.display()))?;
    let fmt = output.and_then(AudioFormat::from_path);
    if matches!(&head[..4], b"RIFF" | b"RF64") {
        if &head[8..] == b"WAVE" && (output.is_none() || fmt == Some(AudioFormat::Wav)) {
            if index != 0 {
                return Err(format!("Wave audio track {index} does not exist"));
            }
            return pcm::wave(&mut file, cancel);
        }
        if &head[8..] == b"AVI " {
            if output.is_some_and(|p| !p.extension().is_some_and(|s| s.eq_ignore_ascii_case("avi")))
            {
                return Err("Use .avi to preserve the AVI picture and timing".into());
            }
            return pcm::avi(&mut file, index, cancel);
        }
    }
    if matches!(
        &head[4..8],
        b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
    ) {
        if let Some(movie) = iso::load(source, &mut file, index, output, cancel)? {
            return Ok(movie);
        }
    }
    if head[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        let mut stream = crate::legacy_footage::matroska_stream::Stream::open(
            source,
            memory_budget::effective_config().mode.is_yolo(),
        )?;
        let video = stream.video().is_ok();
        let tracks = stream.audio().count();
        if output.is_some() && fmt != Some(AudioFormat::Mkv) {
            if video || tracks > 1 {
                return Err("Use Matroska output to preserve the other tracks and timing".into());
            }
        } else if let Some((bits, spans)) = stream.pcm_spans(index)? {
            let audio = stream
                .audio()
                .nth(index)
                .ok_or("Missing Matroska audio track")?;
            let layout = pcm::Layout {
                format: "mkv",
                channels: audio.channels,
                bits,
                padding: 0,
                floating: audio.codec == "A_PCM/FLOAT/IEEE",
                big_endian: audio.codec == "A_PCM/INT/BIG",
                spans,
            };
            return layout.load(&mut file, audio.rate, tracks, video, cancel);
        } else if let Some(sound) =
            crate::legacy_footage::matroska_sound::Sound::read(&mut stream, index, cancel)?
        {
            let t = &sound.samples;
            let lease = reserve(t.frames(), (t.samples.capacity() as u64).saturating_mul(4))?;
            return Ok(Input {
                frames: pairs(t)?,
                rate: t.sample_rate,
                channels: t.channels,
                tracks,
                video,
                kind: Source::Matroska(sound),
                _lease: lease,
            });
        }
    }
    let (program, flags) = audio_io::read_media_container_order(source)?;
    if program.has_video() && output.is_some() && !fmt.is_some_and(|f| f.supports_video()) {
        return Err("Choose a video container to preserve the picture".into());
    }
    let track = program
        .audio
        .get(index)
        .ok_or_else(|| format!("Audio track {index} does not exist"))?;
    let samples = program
        .audio
        .iter()
        .map(|t| t.samples.len() as u64)
        .sum::<u64>();
    let video_bytes = program
        .video_compressed
        .as_ref()
        .map_or(0, |v| v.samples.iter().map(|s| s.len() as u64).sum());
    let lease = reserve(
        track.frames(),
        samples
            .saturating_mul(16)
            .saturating_add(video_bytes.saturating_mul(3)),
    )?;
    Ok(Input {
        frames: pairs(track)?,
        rate: track.sample_rate,
        channels: track.channels,
        tracks: program.audio.len(),
        video: program.has_video(),
        kind: Source::Encoded(program, flags),
        _lease: lease,
    })
}

pub fn operation(x: &Value, cancel: &AtomicBool) -> R<Value> {
    checkpoint(cancel)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let mut config = memory_budget::shared_config();
    if let Some(mode) = x["resource_mode"].as_str().filter(|s| *s != "auto") {
        config.mode = ResourceMode::parse_strict(mode).ok_or("Invalid resource_mode")?;
    }
    let _local = memory_budget::enter_local_config(config);
    let settings = controls(x)?;
    let action = x["action"].as_str().unwrap_or("render");
    let source = path(x, "source")?;
    let track = usize::try_from(x["track"].as_u64().unwrap_or(0)).map_err(|_| "Invalid track")?;
    let workers =
        usize::try_from(x["workers"].as_u64().unwrap_or(0)).map_err(|_| "Invalid workers")?;
    let replace = x["overwrite"].as_bool().unwrap_or(false);
    let bitrate = u32::try_from(x["bitrate_kbps"].as_u64().unwrap_or(0))
        .map_err(|_| "Invalid bitrate_kbps")?;
    let output = if action == "render" {
        if x.get("hardware").is_some() {
            return Err("hardware is a preview setting".into());
        }
        let output = path(x, "output")?;
        validate_destination(source, output, replace)?;
        Some(output)
    } else {
        if ["output", "overwrite", "bitrate_kbps"]
            .iter()
            .any(|k| x.get(k).is_some())
        {
            return Err("Preview does not take output, overwrite or bitrate_kbps".into());
        }
        None
    };
    // Carry this request's CPU team and budget across shared codec calls.
    // Otherwise the writer starts a separate conversion in the saved mode.
    let policy = memory_budget::shared_system_policy();
    let workers = if workers == 0 {
        memory_budget::host_cpu_cores()
    } else {
        workers
    };
    let mut schedule = crate::media_pipeline::compute::ConversionSchedule::new(
        workers,
        memory_budget::delivery_chunk_bytes(
            &policy,
            memory_budget::shared_io_chunk_bytes().unwrap_or(1 << 20),
        ),
    );
    schedule.memory_bytes = policy.system_ceiling();
    let mut input = schedule.run(|| load(source, output, track, cancel))?;
    let rate = input.rate;
    let mut rendered = render(&input.frames, rate, settings, workers, cancel)?;
    let window = ((settings.meter_window_ms * f64::from(rate) / 1000.0).round() as usize).max(1);
    let mut result = json!({
        "operation":"audio_stereo_widening","action":action,"source":source,
        "track":track,"audio_tracks":input.tracks,"video":input.video,"channels":input.channels,
        "frames":input.frames.len(),"sample_rate":rate,"duration_seconds":input.frames.len() as f64 / f64::from(rate),
        "settings":x,"resource_mode":config.mode.key(),"workers":rendered.workers,
        "protected_frames":rendered.protected_frames,
        "before":readings(meter(&input.frames,window,cancel)?,rate),
    });
    let stage = if let Some(output) = output {
        let stage = Stage::new(output)?;
        let unchanged = input.frames == rendered.frames;
        let format = match &mut input.kind {
            Source::Pcm(layout) => {
                if bitrate != 0 {
                    return Err("PCM has no bitrate_kbps setting".into());
                }
                layout.write(source, &stage.0, &mut rendered.frames, cancel)?;
                layout.format
            }
            Source::Movie(movie) => {
                movie.write(
                    source,
                    &stage.0,
                    &rendered.frames,
                    unchanged,
                    bitrate,
                    cancel,
                )?;
                AudioFormat::from_path(output)
                    .ok_or("Unknown movie format")?
                    .extension()
            }
            Source::Matroska(sound) => {
                if bitrate != 0 {
                    return Err("Lossless Matroska output has no bitrate_kbps setting".into());
                }
                if unchanged {
                    copy_media(source, &stage.0, cancel)?;
                } else {
                    for (chunk, frame) in sound
                        .samples
                        .samples
                        .chunks_exact_mut(input.channels)
                        .zip(&rendered.frames)
                    {
                        chunk[0] = frame[0] as f32;
                        chunk[1] = frame[1] as f32;
                    }
                    sound.write(source, &stage.0, cancel)?;
                }
                "mkv"
            }
            Source::Encoded(program, defaults) => {
                let fmt = AudioFormat::resolve_output(output, None)?;
                if bitrate != 0 {
                    fmt.validate_bitrate_kbps(bitrate, Some(input.channels), true)?;
                }
                let t = &mut program.audio[track];
                t.source_f64_samples = None;
                for (chunk, &[l, r]) in t
                    .samples
                    .chunks_exact_mut(input.channels)
                    .zip(&rendered.frames)
                {
                    chunk[0] = l as f32;
                    chunk[1] = r as f32;
                }
                if unchanged && bitrate == 0 && AudioFormat::from_path(source) == Some(fmt) {
                    copy_media(source, &stage.0, cancel)?;
                } else {
                    schedule.run(|| {
                        audio_io::write_media_preserving_order(
                            &stage.0, program, defaults, None, bitrate,
                        )
                    })?;
                }
                fmt.extension()
            }
        };
        result["output"] = json!(output);
        result["format"] = json!(format);
        Some((stage, output))
    } else {
        result["monitor"] = preview(
            &rendered.frames,
            rate,
            action == "mono",
            x["hardware"].as_bool().unwrap_or(true),
            cancel,
        )?;
        None
    };
    let max_delta = input
        .frames
        .iter()
        .zip(&rendered.frames)
        .map(|([l, r], [a, b])| ((l + r) - (a + b)).abs() * 0.5)
        .fold(0.0, f64::max);
    result["mono_peak_error"] = json!(max_delta);
    result["after"] = readings(meter(&rendered.frames, window, cancel)?, rate);
    checkpoint(cancel)?;
    if let Some((stage, output)) = stage {
        result["bytes"] = json!(stage.publish(source, output, replace, cancel)?);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_stereo_widening_avi_continuations_keep_other_streams_and_indexes() {
        use crate::audio_mastering::Soundtrack;
        use crate::legacy_footage::{avi_audio_spans, write_avi, AviVideoCodec};
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("stereo-avi");
        let input = dir.path.join("stereo.avi");
        let output = dir.path.join("mono.avi");
        let pair = Soundtrack::new(48_000, 2, [0.25, -0.125].repeat(2000));
        write_avi(
            &input,
            2,
            1,
            (24, 1),
            AviVideoCodec::Rgb24,
            &[vec![32, 64, 96, 128, 160, 192, 0, 0]],
            &[(&pair, 16), (&pair, 24)],
        )
        .unwrap();
        let mut bytes = fs::read(&input).unwrap();
        let (_, _, _, first) = avi_audio_spans(&mut File::open(&input).unwrap(), 1).unwrap();
        let (at, len) = first[0];
        let samples = bytes[at as usize..at as usize + len].to_vec();
        bytes.extend(b"RIFF");
        bytes.extend((24u32 + len as u32).to_le_bytes());
        bytes.extend(b"AVIXLIST");
        bytes.extend((12u32 + len as u32).to_le_bytes());
        bytes.extend(b"movi02wb");
        bytes.extend((len as u32).to_le_bytes());
        bytes.extend(samples);
        fs::write(&input, &bytes).unwrap();
        let request =
            json!({"source": input, "output": output, "track": 1, "width": 0, "workers": 2});
        let result = crate::engine_cli::operation_cancellable(
            "audio_stereo_widening",
            &request.to_string(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(result["frames"], 4000);
        let (_, _, _, packets) = avi_audio_spans(&mut File::open(&output).unwrap(), 1).unwrap();
        let mut edited = fs::read(output).unwrap();
        assert_eq!(packets.len(), 2);
        for (start, len) in packets {
            let range = start as usize..start as usize + len;
            assert!(edited[range.clone()]
                .chunks_exact(6)
                .all(|frame| frame[..3] == frame[3..]));
            edited[range.clone()].copy_from_slice(&bytes[range]);
        }
        assert_eq!(edited, bytes);
    }

    #[test]
    fn audio_stereo_widening_cancellation_at_publication_preserves_destination() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("stereo-publication");
        let input = dir.path.join("input.wav");
        let output = dir.path.join("output.wav");
        fs::write(&input, b"source").unwrap();
        fs::write(&output, b"original").unwrap();
        let stage = Stage::new(&output).unwrap();
        let folder = stage.0.parent().unwrap().to_owned();
        fs::write(&stage.0, b"new audio").unwrap();
        assert!(stage
            .publish(&input, &output, true, &AtomicBool::new(true))
            .unwrap_err()
            .contains("cancelled"));
        assert_eq!(fs::read(&output).unwrap(), b"original");
        assert!(!folder.exists());
    }
}
