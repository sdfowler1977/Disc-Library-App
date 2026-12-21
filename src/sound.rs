//! File-backed studio audio operations. All processing uses the product's WAV
//! decoder and signal engines; inputs and results are explicit media files.
use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use crate::studio_audio_mixer::{
    Block, BusSettings, EqBand, EqKind, EqSettings, Mixer, Route, TrackSettings,
};
use serde_json::{json, Value};
use std::path::Path;

fn field<'a>(x: &'a Value, key: &str) -> Result<&'a str, String> {
    x.get(key)
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("Missing {key}"))
}
fn number(x: &Value, key: &str, default: f64) -> Result<f64, String> {
    let n = x
        .get(key)
        .map(Value::as_f64)
        .unwrap_or(Some(default))
        .ok_or_else(|| format!("Invalid {key}"))?;
    if n.is_finite() {
        Ok(n)
    } else {
        Err(format!("Invalid {key}"))
    }
}
fn source(x: &Value) -> Result<Soundtrack, String> {
    let path = field(x, "source")?;
    let sound = if path.to_ascii_lowercase().ends_with(".wav") {
        read_wave(Path::new(path)).map_err(|e| e.to_string())?
    } else {
        media_source(path)?
            .audio
            .into_iter()
            .next()
            .ok_or("Source has no audio")?
    };
    if sound.frames() == 0 || sound.samples.iter().any(|v| !v.is_finite()) {
        return Err("Empty or nonfinite source".into());
    }
    Ok(sound)
}
fn second(x: &Value, first: &Soundtrack) -> Result<Soundtrack, String> {
    let path = field(x, "second")?;
    let sound = if path.to_ascii_lowercase().ends_with(".wav") {
        read_wave(Path::new(path)).map_err(|e| e.to_string())?
    } else {
        media_source(path)?
            .audio
            .into_iter()
            .next()
            .ok_or("Second source has no audio")?
    };
    if sound.sample_rate != first.sample_rate
        || sound.channels != first.channels
        || sound.frames() == 0
    {
        return Err("Second WAV must have matching rate and channels and nonzero frames".into());
    }
    Ok(sound)
}
fn save(x: &Value, sound: &Soundtrack, detail: Value) -> Result<Value, String> {
    if sound.frames() == 0 || sound.samples.iter().any(|v| !v.is_finite()) {
        return Err("Invalid output audio".into());
    }
    let path = field(x, "output")?;
    if !path.to_ascii_lowercase().ends_with(".wav") {
        return Err("Audio-only output requires a WAV path".into());
    }
    let destination = Path::new(path);
    if destination.exists()
        || ["source", "second"]
            .iter()
            .any(|key| x[*key].as_str() == Some(path))
    {
        return Err("Output must be a new path, distinct from the sources".into());
    }
    write_wave(destination, sound, WaveFormat::Float32).map_err(|e| e.to_string())?;
    Ok(
        json!({"output": path, "frames": sound.frames(), "channels": sound.channels, "sample_rate": sound.sample_rate, "detail": detail}),
    )
}
fn band(x: &Value) -> Result<EqBand, String> {
    let kind = match x.get("kind").and_then(Value::as_str).unwrap_or("peaking") {
        "peaking" => EqKind::Peaking,
        "low_shelf" => EqKind::LowShelf,
        "high_shelf" => EqKind::HighShelf,
        _ => return Err("Unknown EQ kind".into()),
    };
    let frequency_hz = number(x, "frequency_hz", 1000.0)?;
    let gain_db = number(x, "gain_db", 0.0)?;
    let q = number(x, "q", 1.0)?;
    if frequency_hz <= 0.0 || q <= 0.0 {
        return Err("EQ frequency and Q must be positive".into());
    }
    Ok(EqBand {
        kind,
        frequency_hz,
        gain_db,
        q,
    })
}
fn output_samples(frames: usize, channels: usize) -> Result<Vec<f32>, String> {
    let count = frames
        .checked_mul(channels)
        .ok_or("Output length overflow")?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| "Output allocation failed")?;
    samples.resize(count, 0.0);
    Ok(samples)
}
/// Execute a file-backed audio workflow. `source` and `output` are WAV paths;
/// transitions and synchronization also take `second`.
pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    if name == "time_remap" && x.get("action").and_then(Value::as_str) == Some("preview") {
        return time_remap_preview(x);
    }
    let audio_only_source = x.get("source").and_then(Value::as_str).is_some_and(|s| {
        let lower = s.to_ascii_lowercase();
        [".wav", ".aac", ".ac3"]
            .iter()
            .any(|suffix| lower.ends_with(suffix))
    });
    if matches!(
        name,
        "studio_audio_mixer"
            | "mixer_widgets"
            | "scene_transitions"
            | "time_remap"
            | "multicam_sync"
            | "audio_restoration"
    ) && (x.get("tracks").is_some()
        || x.get("angles").is_some()
        || x.get("media").and_then(Value::as_bool) == Some(true)
        || (x.get("source").is_some() && !audio_only_source))
    {
        return media_operation(name, x);
    }
    let input = source(x)?;
    match name {
        "studio_audio_mixer" | "mixer_widgets" => {
            let mut mixer = Mixer::new(input.sample_rate);
            let bus = mixer
                .add_bus(BusSettings {
                    channels: input.channels,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            check_gain(x, number(x, "gain_db", 0.0)?)?;
            let mut settings = TrackSettings {
                channels: input.channels,
                gain_db: number(x, "gain_db", 0.0)?,
                pan: number(x, "pan", 0.0)?,
                mute: x["mute"].as_bool().unwrap_or(false),
                solo: x["solo"].as_bool().unwrap_or(false),
                ..Default::default()
            };
            if let Some(bands) = x.get("eq_bands") {
                settings.eq = EqSettings {
                    bands: bands
                        .as_array()
                        .ok_or("eq_bands must be an array")?
                        .iter()
                        .map(band)
                        .collect::<Result<_, _>>()?,
                };
            }
            settings.routes.push(Route::post_fader(bus, 0.0));
            mixer.add_track(settings).map_err(|e| e.to_string())?;
            let block = Block::new(input.channels, input.samples).map_err(|e| e.to_string())?;
            let report = mixer.mix(&[block]).map_err(|e| e.to_string())?;
            let output = Soundtrack::new(
                input.sample_rate,
                input.channels,
                report.output.samples().to_vec(),
            );
            let loudness = if name == "mixer_widgets" {
                let mono: Vec<f64> = (0..output.frames())
                    .map(|frame| {
                        (0..output.channels)
                            .map(|channel| {
                                f64::from(output.samples[frame * output.channels + channel])
                            })
                            .sum::<f64>()
                            / output.channels as f64
                    })
                    .collect();
                crate::dazzle_studio_mixer_widgets::gated_loudness_lufs(&mono, output.sample_rate)
            } else {
                report.output_loudness.integrated_lufs
            };
            save(
                x,
                &output,
                json!({"true_peak": crate::studio_audio_mixer::true_peak(&report.output), "loudness_lufs": loudness}),
            )
        }
        "audio_restoration" => {
            let (restored, report) = restore_track(&input, x)?;
            save(x, &restored, report)
        }
        "scene_transitions" => {
            let other = second(x, &input)?;
            let frames = input.frames().max(other.frames());
            let fade = number(
                x,
                "duration_seconds",
                frames as f64 / input.sample_rate as f64,
            )?;
            if fade <= 0.0 {
                return Err("duration_seconds must be positive".into());
            }
            let fade_ms = (fade * 1000.0).round();
            if !fade_ms.is_finite() || fade_ms > u64::MAX as f64 {
                return Err("Fade duration overflow".into());
            }
            let fade_ms = fade_ms.max(1.0) as u64;
            let shape = crate::scene_transitions::AudioShape::parse(
                x["shape"].as_str().unwrap_or("equal_power"),
            )
            .ok_or("Unknown audio shape")?;
            let plan = crate::scene_transitions::AudioPlan::CrossFade(shape);
            let fade_frames = (fade * input.sample_rate as f64).round().max(1.0) as usize;
            let mut samples = output_samples(frames, input.channels)?;
            for frame in 0..frames {
                let elapsed_ms =
                    ((frame as f64 / input.sample_rate as f64) * 1000.0).round() as u64;
                let (left, right) = plan.gains(elapsed_ms, fade_ms);
                let a = left as f32 / crate::scene_transitions::FULL_SCALE as f32;
                let b = right as f32 / crate::scene_transitions::FULL_SCALE as f32;
                for channel in 0..input.channels {
                    let i = frame * input.channels + channel;
                    samples[i] = input.samples.get(i).copied().unwrap_or(0.0) * a
                        + other.samples.get(i).copied().unwrap_or(0.0) * b;
                }
            }
            save(
                x,
                &Soundtrack::new(input.sample_rate, input.channels, samples),
                json!({"fade_frames": fade_frames}),
            )
        }
        "time_remap" => {
            let ramp = build_speed_ramp(x, input.duration())?;
            let layout = ramp.layout();
            let workers = parse_workers(x)?;
            let audio_stretch = parse_audio_stretch(x)?;
            let remapped = remap_soundtrack(&input, &ramp, &layout, x, workers)?;
            let speed = number(x, "speed", 1.0)?;
            save(
                x,
                &remapped,
                json!({
                    "speed": speed,
                    "audio_stretch": audio_stretch,
                    "workers": workers,
                    "output_duration_seconds": layout.output_duration(),
                    "segments": ramp.segments().len(),
                }),
            )
        }
        "multicam_sync" => {
            use crate::multicam_sync::{AudioSolver, SyncSettings};
            let other = second(x, &input)?;
            let count = |key: &str, default: usize| -> Result<usize, String> {
                match x.get(key) {
                    None => Ok(default),
                    Some(value) => value
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| format!("Invalid {key}")),
                }
            };
            // Lags outside the recordings have no overlapping samples.
            let max_lag = count("max_lag", input.sample_rate as usize)?
                .min(input.frames().max(other.frames()));
            let window = count("window", input.frames().min(other.frames()))?;
            let settings = SyncSettings::new(
                max_lag,
                window,
                (window / 2).max(1),
                count("min_overlap", (window / 2).max(2))?,
                0.0,
                0.0,
            )
            .map_err(|e| e.to_string())?;
            let estimate = AudioSolver::new(settings)
                .map_err(|e| e.to_string())?
                .estimate(&input.channel(0), &other.channel(0))
                .map_err(|e| e.to_string())?;
            let offset = estimate.offset_samples.round() as isize;
            let first_start = offset.saturating_neg().max(0) as usize;
            let second_start = offset.max(0) as usize;
            let frames = (first_start + input.frames()).max(second_start + other.frames());
            let mut samples = output_samples(frames, input.channels)?;
            for (start, track) in [(first_start, &input), (second_start, &other)] {
                for (dst, src) in samples[start * input.channels..]
                    .iter_mut()
                    .zip(&track.samples)
                {
                    *dst += src * 0.5;
                }
            }
            save(
                x,
                &Soundtrack::new(input.sample_rate, input.channels, samples),
                json!({"offset_samples": estimate.offset_samples, "correlation": estimate.correlation}),
            )
        }
        _ => Err("Unknown audio operation".into()),
    }
}

/// Optional user limits are shared by live track changes and file mixes.
pub fn check_gain(options: &Value, gain: f64) -> Result<(), String> {
    if gain < number(options, "minimum_gain_db", f64::MIN)?
        || gain > number(options, "maximum_gain_db", f64::MAX)?
    {
        return Err("Track gain is outside the configured range in decibels".into());
    }
    Ok(())
}

fn media_source(path: &str) -> Result<crate::footage::Clip, String> {
    crate::footage::read(Path::new(path))
}

fn media_save(x: &Value, clip: &crate::footage::Clip, sources: &[String]) -> Result<Value, String> {
    let output = field(x, "output")?;
    let suffix = if clip.frames.is_empty() {
        ".wav"
    } else {
        ".mp4"
    };
    if !output.to_ascii_lowercase().ends_with(suffix) {
        return Err(format!("Output requires a {suffix} path"));
    }
    if Path::new(output).exists() || sources.iter().any(|source| source == output) {
        return Err("Output must be a new path, distinct from the sources".into());
    }
    let bitrate = x
        .get("bitrate_kbps")
        .and_then(Value::as_u64)
        .unwrap_or(8000);
    let bitrate = u32::try_from(bitrate).map_err(|_| "Invalid bitrate_kbps")?;
    crate::footage::write(Path::new(output), clip, bitrate)?;
    Ok(
        json!({"output":output,"video_frames":clip.frames.len(),"audio_frames":clip.audio.iter().map(Soundtrack::frames).max().unwrap_or(0),"audio_tracks":clip.audio.len(),"width":clip.width,"height":clip.height}),
    )
}

fn media_rate(clip: &crate::footage::Clip) -> Result<f64, String> {
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("Invalid frame rate".into());
    }
    Ok(clip.fps.0 as f64 / clip.fps.1 as f64)
}

fn media_match(a: &crate::footage::Clip, b: &crate::footage::Clip) -> Result<(), String> {
    if a.width != b.width || a.height != b.height || a.fps != b.fps {
        return Err("Video sources require matching dimensions and frame rates".into());
    }
    Ok(())
}

fn restore_track(input: &Soundtrack, options: &Value) -> Result<(Soundtrack, Value), String> {
    use crate::audio_restoration::{
        AudioProgram, DenoiseMethod, ImpulseDetector, LevelMeasure, NoiseLearning, RestorationRack,
    };
    if input.frames() == 0 || input.samples.iter().any(|v| !v.is_finite()) {
        return Err("Invalid restoration soundtrack".into());
    }
    let mut program = AudioProgram::mono(
        input.sample_rate,
        input.channel(0).into_iter().map(f64::from).collect(),
    );
    for channel in 1..input.channels {
        program.add_channel(input.channel(channel).into_iter().map(f64::from).collect());
    }
    let mut rack = RestorationRack::new(Default::default()).map_err(|e| e.to_string())?;
    let settings = rack.settings_mut();
    for (key, enabled) in [
        ("de_click", &mut settings.de_click.enabled),
        ("de_hum", &mut settings.de_hum.enabled),
        ("denoise", &mut settings.denoise.enabled),
        ("de_esser", &mut settings.de_esser.enabled),
        ("leveler", &mut settings.leveler.enabled),
    ] {
        if let Some(value) = options.get(key) {
            *enabled = value.as_bool().ok_or_else(|| format!("Invalid {key}"))?;
        }
    }
    if let Some(value) = options.get("noise_learning") {
        settings.denoise.learning = match value.as_str().ok_or("Invalid noise_learning")? {
            "quietest" => NoiseLearning::QuietestFrames {
                share: number(options, "noise_share", 0.15)?,
            },
            "leading" => NoiseLearning::LeadingSamples {
                count: options
                    .get("noise_leading_samples")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("Invalid noise_leading_samples")?,
            },
            _ => return Err("Unknown noise_learning".into()),
        };
    }
    if let Some(value) = options.get("denoise_method") {
        settings.denoise.method = match value.as_str().ok_or("Invalid denoise_method")? {
            "wiener" => DenoiseMethod::Wiener,
            "spectral_subtraction" => DenoiseMethod::SpectralSubtraction,
            _ => return Err("Unknown denoise_method".into()),
        };
    }
    if let Some(value) = options.get("impulse_detector") {
        settings.de_click.detector = match value.as_str().ok_or("Invalid impulse_detector")? {
            "median" => ImpulseDetector::Median,
            "linear_prediction" => ImpulseDetector::LinearPrediction,
            "both" => ImpulseDetector::Both,
            _ => return Err("Unknown impulse_detector".into()),
        };
    }
    if let Some(value) = options.get("level_measure") {
        settings.leveler.measure = match value.as_str().ok_or("Invalid level_measure")? {
            "rms" => LevelMeasure::Rms,
            "loudness" => LevelMeasure::Loudness,
            _ => return Err("Unknown level_measure".into()),
        };
    }
    settings.de_hum.base_hz = number(options, "hum_hz", settings.de_hum.base_hz)?;
    settings.leveler.target = number(options, "target_level", settings.leveler.target)?;
    let selected = rack.settings();
    let settings_detail = json!({"noise_learning": match selected.denoise.learning {NoiseLearning::QuietestFrames{..}=>"quietest",NoiseLearning::LeadingSamples{..}=>"leading"},
        "denoise_method":match selected.denoise.method {DenoiseMethod::Wiener=>"wiener",DenoiseMethod::SpectralSubtraction=>"spectral_subtraction"},
        "level_measure":match selected.leveler.measure {LevelMeasure::Rms=>"rms",LevelMeasure::Loudness=>"loudness"},
        "hum_hz":selected.de_hum.base_hz,"target_level":selected.leveler.target});
    let report = rack.process(&mut program).map_err(|e| e.to_string())?;
    let mut output = input.clone();
    for channel in 0..input.channels {
        for (frame, sample) in program
            .channel(channel)
            .map_err(|e| e.to_string())?
            .iter()
            .enumerate()
        {
            output.samples[frame * input.channels + channel] = *sample as f32;
        }
    }
    Ok((
        output,
        json!({"sample_rate":program.sample_rate(),"frames":program.length(),"channels":program.channel_count(),
        "clicks_repaired":report.clicks_repaired,"pops_repaired":report.pops_repaired,"hum_frequencies_hz":report.hum_frequencies_hz,
        "hum_notches":report.hum_notches,"noise_profile_bins":report.noise_profile_bins,"noise_frames":report.noise_frames,
        "noise_floor_db":report.noise_floor_db,"sibilance_frames":report.sibilance_frames,"sibilance_reduction_db":report.sibilance_reduction_db,
        "level_in_db":report.level_in_db,"level_out_db":report.level_out_db,"gain_db":report.gain_db,"settings":settings_detail}),
    ))
}

fn media_operation(name: &str, x: &Value) -> Result<Value, String> {
    use crate::footage::Clip;
    let mut sources = Vec::new();
    if name == "audio_restoration" {
        let path = field(x, "source")?;
        let mut clip = media_source(path)?;
        if clip.audio.is_empty() {
            return Err("Source has no audio".into());
        }
        let mut reports = Vec::new();
        for track in &mut clip.audio {
            let (restored, report) = restore_track(track, x)?;
            *track = restored;
            reports.push(report);
        }
        let clicks: u64 = reports
            .iter()
            .filter_map(|report| report["clicks_repaired"].as_u64())
            .sum();
        let pops: u64 = reports
            .iter()
            .filter_map(|report| report["pops_repaired"].as_u64())
            .sum();
        let mut result = media_save(x, &clip, &[path.into()])?;
        result["detail"] = json!({"clicks_repaired":clicks,"pops_repaired":pops,"tracks":reports});
        return Ok(result);
    }
    let result: Clip = match name {
        "studio_audio_mixer" | "mixer_widgets" => {
            let tracks = x.get("tracks").and_then(Value::as_array);
            let mut specs: Vec<&Value> = tracks
                .map(|tracks| tracks.iter().collect())
                .unwrap_or_default();
            if let Some(primary) = x.get("source").and_then(Value::as_str) {
                if !specs
                    .iter()
                    .any(|spec| spec["source"].as_str() == Some(primary))
                {
                    specs.insert(0, x);
                }
            }
            if specs.is_empty() {
                return Err("Mixer requires a source or tracks".into());
            }
            let mut loaded = Vec::new();
            let mut picture = None;
            for spec in specs {
                let path = field(spec, "source")?;
                sources.push(path.into());
                let clip = media_source(path)?;
                if picture.is_none() && !clip.frames.is_empty() {
                    picture = Some((clip.width, clip.height, clip.fps, clip.frames));
                }
                for (track_index, sound) in clip.audio.into_iter().enumerate() {
                    if sound.frames() == 0 {
                        return Err("Empty mixer track".into());
                    }
                    loaded.push((spec, track_index, sound));
                }
            }
            if loaded.is_empty() {
                return Err("Mixer requires at least one audio source".into());
            }
            let mut output_tracks = Vec::new();
            let track_count = loaded.iter().map(|(_, index, _)| *index).max().unwrap_or(0) + 1;
            for track_index in 0..track_count {
                let reference = &loaded
                    .iter()
                    .find(|(_, index, _)| *index == track_index)
                    .ok_or("Missing mixer track")?
                    .2;
                let rate = reference.sample_rate;
                let channels = reference.channels;
                let mut frames = 0usize;
                for (spec, index, sound) in &loaded {
                    if *index != track_index {
                        continue;
                    }
                    if sound.sample_rate != rate || sound.channels != channels {
                        return Err(
                            "Mixer tracks require matching sample rates and channels".into()
                        );
                    }
                    let offset = number(spec, "offset_seconds", 0.0)?;
                    if offset < 0.0 {
                        return Err("offset_seconds must be nonnegative".into());
                    }
                    let start = (offset * rate as f64).round();
                    if !start.is_finite() || start > usize::MAX as f64 {
                        return Err("Track offset overflow".into());
                    }
                    frames = frames.max(
                        (start as usize)
                            .checked_add(sound.frames())
                            .ok_or("Mix duration overflow")?,
                    );
                }
                let mut samples = output_samples(frames, channels)?;
                let any_solo = loaded.iter().any(|(spec, index, _)| {
                    *index == track_index && spec["solo"].as_bool() == Some(true)
                });
                for (spec, index, sound) in &loaded {
                    if *index != track_index {
                        continue;
                    }
                    if spec["mute"].as_bool() == Some(true)
                        || (any_solo && spec["solo"].as_bool() != Some(true))
                    {
                        continue;
                    }
                    let gain_db = number(spec, "gain_db", 0.0)?;
                    check_gain(x, gain_db)?;
                    let gain = 10_f64.powf(gain_db / 20.0) as f32;
                    let pan = number(spec, "pan", 0.0)?;
                    if !(-1.0..=1.0).contains(&pan) {
                        return Err("pan must be between -1 and 1".into());
                    }
                    let start =
                        (number(spec, "offset_seconds", 0.0)? * rate as f64).round() as usize;
                    for frame in 0..sound.frames() {
                        for channel in 0..channels {
                            let balance = if channels == 2 {
                                if channel == 0 {
                                    (1.0 - pan.max(0.0)) as f32
                                } else {
                                    (1.0 + pan.min(0.0)) as f32
                                }
                            } else {
                                1.0
                            };
                            samples[(start + frame) * channels + channel] +=
                                sound.samples[frame * channels + channel] * gain * balance;
                        }
                    }
                }
                let mut soundtrack = loaded
                    .iter()
                    .find(|(_, index, _)| *index == track_index)
                    .ok_or("Missing mixer track")?
                    .2
                    .clone();
                soundtrack.samples = samples;
                output_tracks.push(soundtrack);
            }
            let (width, height, fps, frames) = picture.unwrap_or((0, 0, (0, 1), Vec::new()));
            Clip {
                width,
                height,
                fps,
                frames,
                audio: output_tracks,
            }
        }
        "scene_transitions" => {
            let first_path = field(x, "source")?;
            let second_path = field(x, "second")?;
            sources.extend([first_path.into(), second_path.into()]);
            let mut first = media_source(first_path)?;
            let second = media_source(second_path)?;
            media_match(&first, &second)?;
            if first.frames.is_empty() || second.frames.is_empty() {
                return Err("Transition requires two video sources".into());
            }
            let rate = media_rate(&first)?;
            let duration = number(x, "duration_seconds", 1.0)?;
            if duration < 0.0 {
                return Err("duration_seconds must be nonnegative".into());
            }
            let overlap = ((duration * rate).round() as usize)
                .min(first.frames.len())
                .min(second.frames.len());
            let first_video_frames = first.frames.len();
            let style = x["style"].as_str().unwrap_or("cross_fade");
            let mut frames = Vec::new();
            frames
                .try_reserve(
                    first
                        .frames
                        .len()
                        .checked_add(second.frames.len())
                        .ok_or("Transition length overflow")?,
                )
                .map_err(|_| "Transition allocation failed")?;
            frames.extend(first.frames.drain(..first.frames.len() - overlap));
            for i in 0..overlap {
                let p = if overlap == 1 {
                    1.0
                } else {
                    i as f64 / (overlap - 1) as f64
                };
                let a = &first.frames[i];
                let b = &second.frames[i];
                if a.len() != b.len() {
                    return Err("Frame shape mismatch".into());
                }
                let mut blended = Vec::with_capacity(a.len());
                for (pixel, (&left, &right)) in a.iter().zip(b).enumerate() {
                    let fraction = match style {
                        "cut" => 1.0,
                        "cross_fade" => p,
                        "wipe" => {
                            if pixel / 3 % first.width < (p * first.width as f64) as usize {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        _ => return Err("Unknown transition style".into()),
                    };
                    blended.push(
                        ((left as f64 * (1.0 - fraction) + right as f64 * fraction).round() as u16)
                            .min(255) as u8,
                    );
                }
                frames.push(blended);
            }
            frames.extend(second.frames.into_iter().skip(overlap));
            let mut audio = Vec::new();
            for track_index in 0..first.audio.len().max(second.audio.len()) {
                let a_track = first.audio.get(track_index);
                let b_track = second.audio.get(track_index);
                let format = a_track.or(b_track).ok_or("Missing transition soundtrack")?;
                let sample_rate = format.sample_rate;
                let channels = format.channels;
                if let (Some(a), Some(b)) = (a_track, b_track) {
                    if a.sample_rate != b.sample_rate || a.channels != b.channels {
                        return Err("Transition soundtracks require matching formats".into());
                    }
                }
                let first_samples =
                    ((first_video_frames as f64 / rate) * sample_rate as f64).round() as usize;
                let overlap_samples =
                    ((overlap as f64 / rate) * sample_rate as f64).round() as usize;
                let total_samples =
                    ((frames.len() as f64 / rate) * sample_rate as f64).round() as usize;
                let second_start = first_samples.saturating_sub(overlap_samples);
                let mut samples = output_samples(total_samples, channels)?;
                let shape = crate::scene_transitions::AudioShape::parse(
                    x["shape"].as_str().unwrap_or("equal_power"),
                )
                .ok_or("Unknown audio shape")?;
                for frame in 0..total_samples {
                    let (gain_a, gain_b) = if overlap_samples == 0 {
                        if frame < second_start {
                            (1.0, 0.0)
                        } else {
                            (0.0, 1.0)
                        }
                    } else if frame < second_start {
                        (1.0, 0.0)
                    } else if frame >= first_samples {
                        (0.0, 1.0)
                    } else {
                        let p = if overlap_samples == 1 {
                            1.0
                        } else {
                            (frame - second_start) as f64 / (overlap_samples - 1) as f64
                        };
                        (shape.fall(p), shape.rise(p))
                    };
                    for channel in 0..channels {
                        let a = a_track
                            .and_then(|sound| sound.samples.get(frame * channels + channel))
                            .copied()
                            .unwrap_or(0.0);
                        let b_frame = frame.saturating_sub(second_start);
                        let b = if frame >= second_start {
                            b_track
                                .and_then(|sound| sound.samples.get(b_frame * channels + channel))
                                .copied()
                                .unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        samples[frame * channels + channel] = a * gain_a as f32 + b * gain_b as f32;
                    }
                }
                let mut soundtrack = format.clone();
                soundtrack.samples = samples;
                audio.push(soundtrack);
            }
            Clip {
                width: first.width,
                height: first.height,
                fps: first.fps,
                frames,
                audio,
            }
        }
        "time_remap" => {
            let path = field(x, "source")?;
            sources.push(path.into());
            let clip = media_source(path)?;
            if clip.frames.is_empty() {
                return Err("Time remap requires video".into());
            }
            let rate = media_rate(&clip)?;
            let duration = clip.frames.len() as f64 / rate;
            let ramp = build_speed_ramp(x, duration)?;
            let layout = ramp.layout();
            let count = (layout.output_duration() * rate).ceil();
            if !count.is_finite() || count > usize::MAX as f64 {
                return Err("Output duration overflow".into());
            }
            let (interpolation_label, method) = parse_interpolation(x)?;
            let width = u32::try_from(clip.width).map_err(|_| "Picture width overflow")?;
            let height = u32::try_from(clip.height).map_err(|_| "Picture height overflow")?;
            let settings = parse_motion_settings(x, width, height)?;
            let workers = settings.effective_workers();
            let audio_stretch = parse_audio_stretch(x)?;
            let pictures = clip_to_pictures(&clip)?;
            let rendered = crate::time_remap::render_frames_with_settings(
                &pictures, &layout, rate, rate, method, settings,
            )
            .map_err(|e| e.to_string())?;
            let frames = pictures_to_rgb24(&rendered);
            let audio = clip
                .audio
                .into_iter()
                .map(|track| remap_soundtrack(&track, &ramp, &layout, x, workers))
                .collect::<Result<Vec<_>, _>>()?;
            let out_clip = Clip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio,
            };
            let mut receipt = media_save(x, &out_clip, &sources)?;
            receipt["frames"] = json!(out_clip.frames.len());
            receipt["workers"] = json!(workers);
            receipt["refinements"] = json!(settings.refinements);
            receipt["interpolation"] = json!(interpolation_label);
            receipt["audio_stretch"] = json!(audio_stretch);
            receipt["output_duration_seconds"] = json!(layout.output_duration());
            receipt["segments"] = json!(ramp.segments().len());
            return Ok(receipt);
        }
        "multicam_sync" => {
            let mut specs: Vec<Value> = x
                .get("angles")
                .map(|angles| {
                    angles
                        .as_array()
                        .ok_or("angles must be an array")
                        .map(|items| items.to_vec())
                })
                .transpose()?
                .unwrap_or_default();
            if let Some(primary) = x.get("source").and_then(Value::as_str) {
                if let Some(index) = specs
                    .iter()
                    .position(|spec| spec["source"].as_str() == Some(primary))
                {
                    let mut entry = specs.remove(index);
                    if entry.get("timecode_seconds").is_none() {
                        if let Some(value) = x.get("timecode_seconds") {
                            entry["timecode_seconds"] = value.clone();
                        }
                    }
                    specs.insert(0, entry);
                } else {
                    let mut entry = json!({"source":primary});
                    for key in ["timecode_seconds", "offset_seconds"] {
                        if let Some(value) = x.get(key) {
                            entry[key] = value.clone();
                        }
                    }
                    specs.insert(0, entry);
                }
            }
            if let Some(second) = x.get("second").and_then(Value::as_str) {
                if !specs
                    .iter()
                    .any(|spec| spec["source"].as_str() == Some(second))
                {
                    specs.push(json!({"source":second}));
                }
            }
            if specs.is_empty() {
                return Err("multicam requires source, second, or angles".into());
            }
            let mut angles = Vec::new();
            for spec in &specs {
                let path = field(spec, "source")?;
                sources.push(path.into());
                angles.push(media_source(path)?);
            }
            let master = &angles[0];
            if master.frames.is_empty() {
                return Err("Angles require video".into());
            }
            for angle in &angles[1..] {
                media_match(master, angle)?;
            }
            let rate = media_rate(master)?;
            let method = x["sync_method"].as_str().unwrap_or("timecode");
            let mut offsets = vec![0isize; angles.len()];
            for index in 1..angles.len() {
                let seconds = if method == "timecode" {
                    number(&specs[index], "timecode_seconds", 0.0)?
                        - number(&specs[0], "timecode_seconds", 0.0)?
                } else if method == "audio" {
                    let a = master.audio.first().ok_or("Master angle has no audio")?;
                    let b = angles[index].audio.first().ok_or("Angle has no audio")?;
                    if a.sample_rate != b.sample_rate {
                        return Err("Audio rates differ".into());
                    }
                    let count = |key: &str, default: usize| -> Result<usize, String> {
                        x.get(key)
                            .map(|value| {
                                value
                                    .as_u64()
                                    .and_then(|n| usize::try_from(n).ok())
                                    .ok_or_else(|| format!("Invalid {key}"))
                            })
                            .unwrap_or(Ok(default))
                    };
                    let window = count("window", a.frames().min(b.frames()))?;
                    let max_lag = count("max_lag", a.sample_rate as usize)?;
                    let min_overlap = count("min_overlap", (window / 2).max(2))?;
                    let settings = crate::multicam_sync::SyncSettings::new(
                        max_lag,
                        window,
                        (window / 2).max(1),
                        min_overlap,
                        0.0,
                        0.0,
                    )
                    .map_err(|e| e.to_string())?;
                    let estimate = crate::multicam_sync::AudioSolver::new(settings)
                        .map_err(|e| e.to_string())?
                        .estimate(&a.channel(0), &b.channel(0))
                        .map_err(|e| e.to_string())?;
                    estimate.offset_samples / a.sample_rate as f64
                } else {
                    return Err("Unknown sync_method".into());
                };
                offsets[index] = ((seconds + number(&specs[index], "offset_seconds", 0.0)?
                    - number(&specs[0], "offset_seconds", 0.0)?)
                    * rate)
                    .round() as isize;
            }
            let start = offsets.iter().copied().min().unwrap_or(0).min(0);
            let end = angles
                .iter()
                .zip(&offsets)
                .map(|(a, o)| o.saturating_add(a.frames.len() as isize))
                .max()
                .unwrap_or(0);
            let cuts = x.get("cuts").and_then(Value::as_array);
            let mut selected = Vec::new();
            if let Some(cuts) = cuts {
                for cut in cuts {
                    let at = number(cut, "at_seconds", 0.0)?;
                    let angle = cut["angle"].as_u64().ok_or("Invalid cut angle")? as usize;
                    if angle >= angles.len() || at < 0.0 {
                        return Err("Invalid cut".into());
                    }
                    selected.push(((at * rate).round() as isize, angle));
                }
                selected.sort_by_key(|v| v.0);
            }
            let mut frames = Vec::new();
            for frame in start..end {
                let preferred = selected
                    .iter()
                    .take_while(|(at, _)| *at <= frame - start)
                    .last()
                    .map(|(_, angle)| *angle)
                    .unwrap_or(0);
                let angle = if frame - offsets[preferred] >= 0
                    && (frame - offsets[preferred]) < angles[preferred].frames.len() as isize
                {
                    preferred
                } else {
                    (0..angles.len())
                        .find(|&i| {
                            frame - offsets[i] >= 0
                                && frame - offsets[i] < angles[i].frames.len() as isize
                        })
                        .ok_or("No angle covers output frame")?
                };
                frames.push(angles[angle].frames[(frame - offsets[angle]) as usize].clone());
            }
            let audio_mode = x["audio_mode"].as_str().unwrap_or("master");
            let audio = if audio_mode == "master" {
                master.audio.clone()
            } else if audio_mode == "follow" {
                let mut output_tracks = Vec::new();
                for track_index in 0..master.audio.len() {
                    let base = &master.audio[track_index];
                    let mut samples = Vec::new();
                    for frame in start..end {
                        let preferred = selected
                            .iter()
                            .take_while(|(at, _)| *at <= frame - start)
                            .last()
                            .map(|(_, angle)| *angle)
                            .unwrap_or(0);
                        let angle = &angles[preferred];
                        let soundtrack = angle
                            .audio
                            .get(track_index)
                            .ok_or("Selected angle has no matching audio track")?;
                        if soundtrack.sample_rate != base.sample_rate
                            || soundtrack.channels != base.channels
                        {
                            return Err("Angle audio format mismatch".into());
                        }
                        let first = (((frame - offsets[preferred]) as f64 / rate)
                            * base.sample_rate as f64)
                            .round() as isize;
                        let last = ((((frame + 1 - offsets[preferred]) as f64 / rate)
                            * base.sample_rate as f64)
                            .round() as isize)
                            .max(first);
                        for sample in first..last {
                            for channel in 0..base.channels {
                                samples.push(
                                    if sample >= 0 && (sample as usize) < soundtrack.frames() {
                                        soundtrack.samples
                                            [sample as usize * base.channels + channel]
                                    } else {
                                        0.0
                                    },
                                );
                            }
                        }
                    }
                    let mut soundtrack = base.clone();
                    soundtrack.samples = samples;
                    output_tracks.push(soundtrack);
                }
                output_tracks
            } else {
                return Err("Unknown audio_mode".into());
            };
            Clip {
                width: master.width,
                height: master.height,
                fps: master.fps,
                frames,
                audio,
            }
        }
        _ => return Err("Unknown media operation".into()),
    };
    media_save(x, &result, &sources)
}

fn parse_direction(x: &Value) -> Result<crate::time_remap::Direction, String> {
    match x
        .get("direction")
        .and_then(Value::as_str)
        .unwrap_or("forward")
    {
        "forward" => Ok(crate::time_remap::Direction::Forward),
        "reverse" => Ok(crate::time_remap::Direction::Reverse),
        other => Err(format!("Unknown direction: {other}")),
    }
}

fn parse_workers(x: &Value) -> Result<usize, String> {
    match x.get("workers") {
        None => Ok(crate::time_remap::default_workers()),
        Some(value) => {
            let count = value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("Invalid workers")?;
            if count == 0 {
                return Err("workers must be at least one".into());
            }
            Ok(count)
        }
    }
}

fn parse_interpolation(x: &Value) -> Result<(&'static str, crate::time_remap::Interpolation), String> {
    match x
        .get("interpolation")
        .and_then(Value::as_str)
        .unwrap_or("motion")
    {
        "motion" => Ok(("motion", crate::time_remap::Interpolation::Motion)),
        "blend" => Ok(("blend", crate::time_remap::Interpolation::Blend)),
        _ => Err("Unknown interpolation method".into()),
    }
}

fn parse_audio_stretch(x: &Value) -> Result<&'static str, String> {
    match x
        .get("audio_stretch")
        .and_then(Value::as_str)
        .unwrap_or("resample")
    {
        "resample" => Ok("resample"),
        "wsola" => Ok("wsola"),
        "phase" => Ok("phase"),
        other => Err(format!("Unknown audio_stretch mode: {other}")),
    }
}

fn parse_motion_settings(
    x: &Value,
    width: u32,
    height: u32,
) -> Result<crate::time_remap::MotionSettings, String> {
    let refinements = match x.get("refinements") {
        None => crate::time_remap::DEFAULT_REFINEMENTS,
        Some(value) => u32::try_from(value.as_u64().ok_or("Invalid refinements")?)
            .map_err(|_| "Invalid refinements")?,
    };
    let mut settings =
        crate::time_remap::MotionSettings::for_picture_with_refinements(width, height, refinements);
    for (key, target) in [
        ("search_radius", &mut settings.search_radius),
        ("window_radius", &mut settings.window_radius),
    ] {
        if let Some(value) = x.get(key) {
            *target = u32::try_from(value.as_u64().ok_or_else(|| format!("Invalid {key}"))?)
                .map_err(|_| format!("Invalid {key}"))?;
        }
    }
    let workers = parse_workers(x)?;
    settings.with_workers(workers).map_err(|e| e.to_string())
}

fn build_speed_ramp(x: &Value, duration: f64) -> Result<crate::time_remap::SpeedRamp, String> {
    use crate::time_remap::{Direction, RampSegment, RampShape, SpeedProfile, SpeedRamp};
    if let Some(segments) = x.get("segments") {
        let segments = segments.as_array().ok_or("segments must be an array")?;
        if segments.is_empty() {
            return Err("segments must not be empty".into());
        }
        let mut ramp = SpeedRamp::new();
        for seg in segments {
            let kind = seg.get("kind").and_then(Value::as_str).unwrap_or("play");
            match kind {
                "hold" => {
                    let at = number(seg, "at", 0.0)?;
                    let seconds = number(seg, "seconds", 0.0)?;
                    ramp.push(RampSegment::Hold { at, seconds })
                        .map_err(|e| e.to_string())?;
                }
                "play" => {
                    let start = number(seg, "start", 0.0)?;
                    let end = number(seg, "end", duration)?;
                    let direction = parse_direction(seg)?;
                    let profile = if seg.get("from").is_some() || seg.get("to").is_some() {
                        let from = number(seg, "from", 1.0)?;
                        let to = number(seg, "to", from)?;
                        let shape = match seg
                            .get("shape")
                            .and_then(Value::as_str)
                            .unwrap_or("linear")
                        {
                            "linear" => RampShape::Linear,
                            "bezier" => RampShape::Bezier {
                                first: number(seg, "first", from)?,
                                second: number(seg, "second", to)?,
                            },
                            other => return Err(format!("Unknown ramp shape: {other}")),
                        };
                        SpeedProfile::Ramp { from, to, shape }
                    } else {
                        SpeedProfile::Constant(number(seg, "speed", 1.0)?)
                    };
                    ramp.push(RampSegment::Play {
                        start,
                        end,
                        direction,
                        profile,
                    })
                    .map_err(|e| e.to_string())?;
                }
                other => return Err(format!("Unknown ramp segment kind: {other}")),
            }
        }
        return Ok(ramp);
    }
    if let Some(points) = x.get("speed_points") {
        let points = points.as_array().ok_or("speed_points must be an array")?;
        if points.is_empty() {
            return Err("speed_points must not be empty".into());
        }
        let direction = parse_direction(x)?;
        let mut entries = Vec::with_capacity(points.len());
        for point in points {
            let at = number(point, "at_seconds", 0.0)?;
            let speed = number(point, "speed", 1.0)?;
            if speed <= 0.0 || at < 0.0 || at >= duration {
                return Err("Invalid speed point".into());
            }
            let shape = point
                .get("shape")
                .and_then(Value::as_str)
                .unwrap_or("linear")
                .to_owned();
            entries.push((at, speed, shape));
        }
        if entries[0].0 != 0.0 {
            return Err("First speed point must start at zero".into());
        }
        let mut ramp = SpeedRamp::new();
        for i in 0..entries.len() {
            let end = entries.get(i + 1).map(|p| p.0).unwrap_or(duration);
            if end <= entries[i].0 {
                return Err("Speed points must increase".into());
            }
            let from = entries[i].1;
            let to = entries.get(i + 1).map(|p| p.1).unwrap_or(from);
            let shape = match entries[i].2.as_str() {
                "linear" => RampShape::Linear,
                "bezier" => RampShape::Bezier {
                    first: from,
                    second: to,
                },
                other => return Err(format!("Unknown ramp shape: {other}")),
            };
            ramp.push(RampSegment::Play {
                start: entries[i].0,
                end,
                direction,
                profile: SpeedProfile::Ramp { from, to, shape },
            })
            .map_err(|e| e.to_string())?;
        }
        return Ok(ramp);
    }
    let speed = number(x, "speed", 1.0)?;
    if speed <= 0.0 {
        return Err("speed must be positive".into());
    }
    match parse_direction(x)? {
        Direction::Forward => SpeedRamp::constant(duration, speed).map_err(|e| e.to_string()),
        Direction::Reverse => SpeedRamp::reversed(duration, speed).map_err(|e| e.to_string()),
    }
}

fn clip_to_pictures(clip: &crate::footage::Clip) -> Result<Vec<crate::time_remap::Picture>, String> {
    let width = u32::try_from(clip.width).map_err(|_| "Picture width overflow")?;
    let height = u32::try_from(clip.height).map_err(|_| "Picture height overflow")?;
    let mut pictures = Vec::with_capacity(clip.frames.len());
    for frame in &clip.frames {
        if frame.len() != clip.width.saturating_mul(clip.height).saturating_mul(3) {
            return Err("Invalid source frame".into());
        }
        let mut picture = crate::time_remap::Picture::new(width, height);
        for (index, rgb) in frame.chunks_exact(3).enumerate() {
            let colour = crate::time_remap::Colour::new(
                u16::from(rgb[0]) * 257,
                u16::from(rgb[1]) * 257,
                u16::from(rgb[2]) * 257,
            );
            picture.set(index as u32 % width, index as u32 / width, colour);
        }
        pictures.push(picture);
    }
    Ok(pictures)
}

fn picture_to_rgb24(picture: &crate::time_remap::Picture) -> Vec<u8> {
    picture
        .pixels()
        .iter()
        .flat_map(|colour| {
            [colour.r, colour.g, colour.b]
                .map(|sample| ((u32::from(sample) * 255 + 32768) / 65535) as u8)
        })
        .collect()
}

fn pictures_to_rgb24(pictures: &[crate::time_remap::Picture]) -> Vec<Vec<u8>> {
    pictures.iter().map(picture_to_rgb24).collect()
}

fn remap_soundtrack(
    input: &Soundtrack,
    ramp: &crate::time_remap::SpeedRamp,
    layout: &crate::time_remap::RampLayout,
    x: &Value,
    workers: usize,
) -> Result<Soundtrack, String> {
    if input.frames() == 0 {
        return Err("Empty soundtrack".into());
    }
    let stretch = parse_audio_stretch(x)?;
    if stretch == "resample" {
        let out_count = (layout.output_duration() * input.sample_rate as f64).ceil();
        if !out_count.is_finite() || out_count < 1.0 || out_count > usize::MAX as f64 {
            return Err("Audio duration overflow".into());
        }
        let frames = out_count as usize;
        let mut samples = output_samples(frames, input.channels)?;
        for frame in 0..frames {
            let moment = layout
                .source_at(frame as f64 / input.sample_rate as f64)
                .or_else(|| {
                    layout.source_at((frame.saturating_sub(1)) as f64 / input.sample_rate as f64)
                })
                .ok_or("No audio source moment")?;
            let position = (moment.source_time * input.sample_rate as f64)
                .clamp(0.0, (input.frames() - 1) as f64);
            let lo = position.floor() as usize;
            let hi = (lo + 1).min(input.frames() - 1);
            let frac = (position - lo as f64) as f32;
            for channel in 0..input.channels {
                samples[frame * input.channels + channel] =
                    input.samples[lo * input.channels + channel] * (1.0 - frac)
                        + input.samples[hi * input.channels + channel] * frac;
            }
        }
        let mut out = input.clone();
        out.samples = samples;
        return Ok(out);
    }

    let req_frame = x
        .get("stretch_frame")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(1024);
    let req_search = x
        .get("stretch_search")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(256);

    let mut per_channel: Vec<Vec<f64>> = vec![Vec::new(); input.channels];
    let sr = input.sample_rate as f64;
    let total_frames = input.frames();
    for segment in ramp.segments() {
        match *segment {
            crate::time_remap::RampSegment::Hold { seconds, .. } => {
                let hold_samples = (seconds * sr).round().max(1.0) as usize;
                for ch in &mut per_channel {
                    ch.extend(std::iter::repeat_n(0.0, hold_samples));
                }
            }
            crate::time_remap::RampSegment::Play {
                start,
                end,
                direction,
                profile,
            } => {
                let s0 = (start * sr).floor().clamp(0.0, total_frames as f64) as usize;
                let s1 = (end * sr).ceil().clamp(0.0, total_frames as f64) as usize;
                let seg_len = s1.saturating_sub(s0);
                if seg_len == 0 {
                    continue;
                }
                let mut seg_channels = Vec::with_capacity(input.channels);
                for ch in 0..input.channels {
                    let mut buf: Vec<f64> = (s0..s1)
                        .map(|f| f64::from(input.samples[f * input.channels + ch]))
                        .collect();
                    if direction == crate::time_remap::Direction::Reverse {
                        buf.reverse();
                    }
                    seg_channels.push(buf);
                }
                let ratio = profile.mean();
                let stretched = if stretch == "wsola" {
                    let eff_frame = req_frame.min(seg_len).max(2);
                    if seg_len >= eff_frame && eff_frame >= 2 {
                        let eff_search = req_search.min(seg_len.saturating_sub(eff_frame));
                        crate::time_remap::stretch_channels_wsola(
                            &seg_channels,
                            ratio,
                            eff_frame,
                            eff_search,
                            workers,
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        seg_channels
                    }
                } else {
                    let mut eff_frame = req_frame.next_power_of_two().max(4);
                    while eff_frame > seg_len && eff_frame > 4 {
                        eff_frame /= 2;
                    }
                    crate::time_remap::stretch_channels_phase(
                        &seg_channels,
                        ratio,
                        eff_frame,
                        workers,
                    )
                    .map_err(|e| e.to_string())?
                };
                for (dst, src) in per_channel.iter_mut().zip(stretched) {
                    dst.extend(src);
                }
            }
        }
    }
    let out_frames = per_channel.iter().map(Vec::len).min().unwrap_or(0);
    if out_frames == 0 {
        return Err("Time-stretched soundtrack is empty".into());
    }
    let mut samples = output_samples(out_frames, input.channels)?;
    for f in 0..out_frames {
        for ch in 0..input.channels {
            samples[f * input.channels + ch] = per_channel[ch][f].clamp(-1.0, 1.0) as f32;
        }
    }
    let mut out = input.clone();
    out.samples = samples;
    Ok(out)
}

/// Evaluate a time-remap curve and optionally synthesize a single preview frame
/// from a real video source using the configured refinement and worker count.
pub fn time_remap_preview(x: &Value) -> Result<Value, String> {
    let workers = parse_workers(x)?;
    let (interpolation_label, method) = parse_interpolation(x)?;
    let audio_stretch = parse_audio_stretch(x)?;
    let refinements = match x.get("refinements") {
        None => crate::time_remap::DEFAULT_REFINEMENTS,
        Some(value) => u32::try_from(value.as_u64().ok_or("Invalid refinements")?)
            .map_err(|_| "Invalid refinements")?,
    };

    let mut source_clip: Option<crate::footage::Clip> = None;
    let (source_duration, source_frames, source_rate) = if let Some(path) =
        x.get("source").and_then(Value::as_str).filter(|s| !s.is_empty())
    {
        if path.to_ascii_lowercase().ends_with(".wav") {
            let wav = read_wave(Path::new(path)).map_err(|e| e.to_string())?;
            let rate = number(x, "source_rate", wav.sample_rate as f64)?;
            (wav.duration(), wav.frames() as u64, rate)
        } else {
            let clip = media_source(path)?;
            if clip.frames.is_empty() {
                return Err("Preview source has no video frames".into());
            }
            let rate = media_rate(&clip)?;
            let count = clip.frames.len() as u64;
            let dur = count as f64 / rate;
            source_clip = Some(clip);
            (dur, count, rate)
        }
    } else {
        let rate = number(x, "source_rate", number(x, "fps", 24.0)?)?;
        let duration = number(x, "duration", 1.0)?;
        let frames = x
            .get("source_frames")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| (duration * rate).round().max(1.0) as u64);
        (duration, frames, rate)
    };
    let output_rate = number(x, "output_rate", source_rate)?;
    let ramp = build_speed_ramp(x, source_duration)?;
    let layout = ramp.layout();
    let samples = crate::time_remap::sample_frames(&layout, source_frames, source_rate, output_rate)
        .map_err(|e| e.to_string())?;
    let target_index = if let Some(idx) = x.get("preview_frame").and_then(Value::as_u64) {
        (idx as usize).min(samples.len().saturating_sub(1))
    } else if let Some(at) = x.get("preview_seconds").and_then(Value::as_f64) {
        if !at.is_finite() || at < 0.0 {
            return Err("Invalid preview_seconds".into());
        }
        ((at * output_rate).round() as usize).min(samples.len().saturating_sub(1))
    } else {
        samples.len() / 2
    };
    let sample_json = |s: &crate::time_remap::FrameSample| {
        json!({
            "output_index": s.output_index,
            "output_time": s.output_time,
            "source_time": s.source_time,
            "source_frame": s.source_frame,
            "next_source_frame": s.next_source_frame,
            "fraction": s.fraction,
            "direction": match s.direction {
                crate::time_remap::Direction::Forward => "forward",
                crate::time_remap::Direction::Reverse => "reverse",
            }
        })
    };
    let preview_samples: Vec<Value> = samples.iter().take(64).map(sample_json).collect();
    let mut response = json!({
        "preview": true,
        "source_duration_seconds": source_duration,
        "output_duration_seconds": layout.output_duration(),
        "source_frames": source_frames,
        "output_frames": samples.len(),
        "frames": samples.len(),
        "source_rate": source_rate,
        "output_rate": output_rate,
        "workers": workers,
        "refinements": refinements,
        "interpolation": interpolation_label,
        "audio_stretch": audio_stretch,
        "segments": ramp.segments().len(),
        "preview_frame": target_index,
        "selected_sample": samples.get(target_index).map(sample_json),
        "samples": preview_samples,
    });

    if let (Some(clip), Some(sample)) = (source_clip.as_ref(), samples.get(target_index)) {
        let width = u32::try_from(clip.width).map_err(|_| "Picture width overflow")?;
        let height = u32::try_from(clip.height).map_err(|_| "Picture height overflow")?;
        let settings = parse_motion_settings(x, width, height)?;
        let pictures = clip_to_pictures(clip)?;
        let first = &pictures[sample.source_frame as usize];
        let second = &pictures[sample.next_source_frame as usize];
        let synthesized = if sample.source_frame == sample.next_source_frame || sample.fraction == 0.0
        {
            first.clone()
        } else {
            match method {
                crate::time_remap::Interpolation::Blend => {
                    crate::time_remap::blend(first, second, sample.fraction)
                        .map_err(|e| e.to_string())?
                }
                crate::time_remap::Interpolation::Motion => {
                    let motion = crate::time_remap::estimate_motion_pair(first, second, settings)
                        .map_err(|e| e.to_string())?;
                    crate::time_remap::synthesize_with_workers(
                        first,
                        second,
                        sample.fraction,
                        &motion,
                        settings.effective_workers(),
                    )
                    .map_err(|e| e.to_string())?
                }
            }
        };
        let rgb = picture_to_rgb24(&synthesized);
        let checksum: u64 = rgb.iter().map(|&b| u64::from(b)).sum();
        response["width"] = json!(width);
        response["height"] = json!(height);
        response["pixel_sum"] = json!(checksum);
        if let Some(output) = x.get("output").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            let out_path = Path::new(output);
            if out_path.exists() {
                return Err("Preview output already exists".into());
            }
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            if output.to_ascii_lowercase().ends_with(".ppm") {
                let mut file = format!("P6\n{width} {height}\n255\n").into_bytes();
                file.extend_from_slice(&rgb);
                std::fs::write(out_path, file).map_err(|e| e.to_string())?;
            } else if output.to_ascii_lowercase().ends_with(".png") {
                let packed: Vec<u32> = rgb
                    .chunks_exact(3)
                    .map(|p| (u32::from(p[0]) << 16) | (u32::from(p[1]) << 8) | u32::from(p[2]))
                    .collect();
                let png = crate::snapshot_png::encode(width as usize, height as usize, &packed, &[]);
                std::fs::write(out_path, png).map_err(|e| e.to_string())?;
            } else {
                return Err("Time-remap preview output requires a .ppm or .png path".into());
            }
            response["output"] = json!(output);
        }
    }
    Ok(response)
}
