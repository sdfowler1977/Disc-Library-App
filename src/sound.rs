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
        || x.get("speed_points").is_some()
        || x.get("media").and_then(Value::as_bool) == Some(true)
        || x.get("source").and_then(Value::as_str).is_some_and(|s| {
            let lower = s.to_ascii_lowercase();
            ![".wav", ".aac", ".ac3", ".mp2", ".m4a"]
                .iter()
                .any(|suffix| lower.ends_with(suffix))
        }))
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
            let speed = number(x, "speed", 1.0)?;
            if speed <= 0.0 {
                return Err("speed must be positive".into());
            }
            let ramp = crate::time_remap::SpeedRamp::constant(input.duration(), speed)
                .map_err(|e| e.to_string())?;
            let layout = ramp.layout();
            let output_frames = (layout.output_duration() * input.sample_rate as f64).ceil();
            if !output_frames.is_finite()
                || output_frames < 1.0
                || output_frames > usize::MAX as f64
            {
                return Err("Output duration overflow".into());
            }
            let frames = output_frames as usize;
            let mut samples = output_samples(frames, input.channels)?;
            for frame in 0..frames {
                let moment = layout
                    .source_at(frame as f64 / input.sample_rate as f64)
                    .ok_or("No source moment")?;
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
            save(
                x,
                &Soundtrack::new(input.sample_rate, input.channels, samples),
                json!({"speed":speed}),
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
            use crate::time_remap::{Direction, RampSegment, RampShape, SpeedProfile, SpeedRamp};
            let path = field(x, "source")?;
            sources.push(path.into());
            let clip = media_source(path)?;
            if clip.frames.is_empty() {
                return Err("Time remap requires video".into());
            }
            let duration = clip.frames.len() as f64 / media_rate(&clip)?;
            let mut ramp = SpeedRamp::new();
            if let Some(points) = x.get("speed_points") {
                let points = points.as_array().ok_or("speed_points must be an array")?;
                if points.is_empty() {
                    return Err("speed_points must not be empty".into());
                }
                let mut entries = Vec::new();
                for point in points {
                    let at = number(point, "at_seconds", 0.0)?;
                    let speed = number(point, "speed", 1.0)?;
                    if speed <= 0.0 || at < 0.0 || at >= duration {
                        return Err("Invalid speed point".into());
                    }
                    entries.push((at, speed));
                }
                if entries[0].0 != 0.0 {
                    return Err("First speed point must start at zero".into());
                }
                for i in 0..entries.len() {
                    let end = entries.get(i + 1).map(|p| p.0).unwrap_or(duration);
                    if end <= entries[i].0 {
                        return Err("Speed points must increase".into());
                    }
                    let to = entries.get(i + 1).map(|p| p.1).unwrap_or(entries[i].1);
                    ramp.push(RampSegment::Play {
                        start: entries[i].0,
                        end,
                        direction: Direction::Forward,
                        profile: SpeedProfile::Ramp {
                            from: entries[i].1,
                            to,
                            shape: RampShape::Linear,
                        },
                    })
                    .map_err(|e| e.to_string())?;
                }
            } else {
                ramp = SpeedRamp::constant(duration, number(x, "speed", 1.0)?)
                    .map_err(|e| e.to_string())?;
            }
            let layout = ramp.layout();
            let rate = media_rate(&clip)?;
            let count = (layout.output_duration() * rate).ceil();
            if !count.is_finite() || count > usize::MAX as f64 {
                return Err("Output duration overflow".into());
            }
            let interpolation = x["interpolation"].as_str().unwrap_or("motion");
            let method = match interpolation {
                "motion" => crate::time_remap::Interpolation::Motion,
                "blend" => crate::time_remap::Interpolation::Blend,
                _ => return Err("Unknown interpolation method".into()),
            };
            let width = u32::try_from(clip.width).map_err(|_| "Picture width overflow")?;
            let height = u32::try_from(clip.height).map_err(|_| "Picture height overflow")?;
            let mut settings = crate::time_remap::MotionSettings::for_picture(width, height);
            for (key, target) in [
                ("refinements", &mut settings.refinements),
                ("search_radius", &mut settings.search_radius),
                ("window_radius", &mut settings.window_radius),
            ] {
                if let Some(value) = x.get(key) {
                    *target =
                        u32::try_from(value.as_u64().ok_or_else(|| format!("Invalid {key}"))?)
                            .map_err(|_| format!("Invalid {key}"))?;
                }
            }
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
            let rendered = crate::time_remap::render_frames_with_settings(
                &pictures, &layout, rate, rate, method, settings,
            )
            .map_err(|e| e.to_string())?;
            let frames: Vec<Vec<u8>> = rendered
                .iter()
                .map(|picture| {
                    picture
                        .pixels()
                        .iter()
                        .flat_map(|colour| {
                            [colour.r, colour.g, colour.b]
                                .map(|sample| ((u32::from(sample) * 255 + 32768) / 65535) as u8)
                        })
                        .collect()
                })
                .collect();
            let audio = clip
                .audio
                .into_iter()
                .map(|a| -> Result<Soundtrack, String> {
                    if a.frames() == 0 {
                        return Err("Empty soundtrack".into());
                    }
                    let out_count = (layout.output_duration() * a.sample_rate as f64).ceil();
                    if !out_count.is_finite() || out_count > usize::MAX as f64 {
                        return Err("Audio duration overflow".into());
                    }
                    let out_count = out_count as usize;
                    let mut samples = output_samples(out_count, a.channels)?;
                    for index in 0..out_count {
                        let moment = layout
                            .source_at(index as f64 / a.sample_rate as f64)
                            .or_else(|| {
                                layout.source_at(
                                    (index.saturating_sub(1)) as f64 / a.sample_rate as f64,
                                )
                            })
                            .ok_or("No audio source moment")?;
                        let source = (moment.source_time * a.sample_rate as f64).floor() as usize;
                        for channel in 0..a.channels {
                            samples[index * a.channels + channel] =
                                a.samples[source.min(a.frames() - 1) * a.channels + channel];
                        }
                    }
                    let mut track = a;
                    track.samples = samples;
                    Ok(track)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Clip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio,
            }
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
