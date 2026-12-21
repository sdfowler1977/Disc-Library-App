//! File-backed studio audio operations. All processing uses the product's WAV
//! decoder and signal engines; inputs and results are explicit media files.
use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use crate::audio_waveform_editor::{
    build_mp3, choose_ringtone_window, cut_ringtone, is_mp3_xing_or_vbri_frame, kept_regions,
    measure, parse_mp3_frame, slice_mp3_frames, sound_regions, walk_mp3_frames, write_flac,
    write_mp4, write_ogg_flac, AacConfig, AudioBuffer, Mp3Cut, Mp3Frame, Mp4AudioTrack, Region,
    RingtoneSettings, SilenceSettings, WaveformEditor,
};
use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
use crate::studio_audio_mixer::{
    Block, BusSettings, EqBand, EqKind, EqSettings, Mixer, Route, TrackSettings,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    if name == "audio_waveform" {
        return audio_waveform_operation(x);
    }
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

// ---------------------------------------------------------------------------
// The audio waveform editor
// ---------------------------------------------------------------------------

/// The settings the waveform editor works with.
///
/// Every field is a registered setting; the operation input merges them
/// under their field names and the request may name any of them.
struct WaveformSettings {
    threshold_db: f64,
    min_silence_ms: f64,
    keep_padding_ms: f64,
    ringtone_seconds: f64,
    aac_bitrate_kbps: f64,
    format: String,
    output_folder: String,
}

/// The source the waveform editor works on.
///
/// A source the pipeline decodes is held as samples. An MPEG Layer III audio
/// source is held as the bytes of its frames, because the product holds no
/// Layer III decoder and frame-for-frame cutting preserves the stream losslessly.
enum WaveformMaterial {
    Decoded(AudioBuffer),
    Mpeg(Vec<u8>),
}

/// What a written output file holds.
struct WaveformWritten {
    container: &'static str,
    codec: &'static str,
    frames: u64,
    sample_rate: u32,
    channels: usize,
    duration_seconds: f64,
}

impl WaveformWritten {
    fn into_json(self) -> Value {
        json!({
            "container": self.container,
            "codec": self.codec,
            "frames": self.frames,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
        })
    }
}

/// Read the settings the waveform editor works with.
///
/// The silence threshold, the minimum silence, the kept padding, the
/// ringtone length, the AAC bitrate, the output format and the output folder
/// are the registered settings the operation reads. Each one is validated
/// here, so a request that names a bad value fails before any file is read.
fn waveform_settings(x: &Value) -> Result<WaveformSettings, String> {
    let threshold_db = number(x, "silence_threshold_db", -40.0)?;
    let min_silence_ms = number(x, "min_silence_ms", 120.0)?;
    let keep_padding_ms = number(x, "keep_padding_ms", 25.0)?;
    let ringtone_seconds = number(x, "ringtone_seconds", 15.0)?;
    let aac_bitrate_kbps = match x.get("aac_bitrate_kbps") {
        None => 192.0,
        Some(val) => {
            let Some(n) = val
                .as_i64()
                .or_else(|| val.as_u64().and_then(|u| i64::try_from(u).ok()))
            else {
                return Err("Invalid aac_bitrate_kbps".into());
            };
            if n <= 0 {
                return Err("The AAC bitrate must be positive".into());
            }
            if n > i64::from(u32::MAX) {
                return Err("The AAC bitrate is out of range".into());
            }
            n as f64
        }
    };
    let format = match x.get("output_format") {
        None => "wav".to_owned(),
        Some(Value::String(s)) => s.to_ascii_lowercase(),
        Some(_) => return Err("Invalid output_format".into()),
    };
    let output_folder = match x.get("output_folder") {
        None => String::new(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("The waveform editor needs a non-empty output_folder".into());
            }
            trimmed.to_owned()
        }
        Some(_) => return Err("Invalid output_folder".into()),
    };
    if !(threshold_db.is_finite() && threshold_db <= 0.0) {
        return Err("The silence threshold must be a level at or below full scale".into());
    }
    if !(min_silence_ms.is_finite() && min_silence_ms >= 0.0) {
        return Err("The minimum silence must not be negative".into());
    }
    if !(keep_padding_ms.is_finite() && keep_padding_ms >= 0.0) {
        return Err("The kept padding must not be negative".into());
    }
    if !(ringtone_seconds.is_finite() && ringtone_seconds > 0.0) {
        return Err("The ringtone length must be positive".into());
    }
    if ringtone_seconds > crate::settings_registry::MAX_AUDIO_WAVEFORM_RINGTONE_SECONDS {
        return Err(format!(
            "The ringtone length must be at most {:.0} seconds",
            crate::settings_registry::MAX_AUDIO_WAVEFORM_RINGTONE_SECONDS
        ));
    }
    if !(aac_bitrate_kbps.is_finite() && aac_bitrate_kbps > 0.0) {
        return Err("The AAC bitrate must be positive".into());
    }
    if !matches!(format.as_str(), "wav" | "mp3" | "m4a" | "m4r" | "flac" | "ogg") {
        return Err("The waveform editor writes wav, mp3, m4a, m4r, flac or ogg".into());
    }
    Ok(WaveformSettings {
        threshold_db,
        min_silence_ms,
        keep_padding_ms,
        ringtone_seconds,
        aac_bitrate_kbps,
        format,
        output_folder,
    })
}

pub(crate) fn validate_waveform_settings(x: &Value) -> Result<(), String> {
    waveform_settings(x).map(|_| ())
}

/// Whether the bytes are an MPEG Layer III (MP3) elementary stream.
///
/// MPEG Layer I/II streams are decoded by the product's audio decoder, while
/// Layer III streams (bare or prefixed with an ID3 tag) are handled
/// frame-for-frame.
fn waveform_is_mpeg_layer3(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"ID3") {
        return walk_mp3_frames(bytes)
            .map(|frames| frames.first().is_some_and(|frame| frame.layer == 3))
            .unwrap_or(false);
    }
    bytes.len() >= 4
        && bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && (bytes[1] & 0x06) == 0x02
        && parse_mp3_frame(bytes, 0).is_ok()
}

/// Read the source and decide how the waveform editor works on it.
fn waveform_material(path: &Path) -> Result<WaveformMaterial, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if waveform_is_mpeg_layer3(&bytes) {
        let frames = walk_mp3_frames(&bytes)?;
        if frames.is_empty() {
            return Err(format!("{} holds no MPEG audio frames", path.display()));
        }
        return Ok(WaveformMaterial::Mpeg(bytes));
    }
    let clip =
        crate::footage::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let track = clip
        .audio
        .first()
        .ok_or_else(|| format!("{} carries no audio track", path.display()))?;
    if track.samples.is_empty() {
        return Err(format!("{} carries an empty audio track", path.display()));
    }
    if track.samples.iter().any(|value| !value.is_finite()) {
        return Err(format!("{} carries samples outside the range", path.display()));
    }
    let buffer = AudioBuffer::from_f32(&track.samples, track.channels, track.sample_rate)
        .map_err(|error| error.to_string())?;
    Ok(WaveformMaterial::Decoded(buffer))
}

/// The samples of a decoded source.
fn waveform_decoded(material: &WaveformMaterial) -> Result<&AudioBuffer, String> {
    match material {
        WaveformMaterial::Decoded(buffer) => Ok(buffer),
        WaveformMaterial::Mpeg(_) => Err(
            "An MPEG audio source holds no decoded samples; analyze reports its frame structure \
             and cut, ringtone and export slice it frame-for-frame"
                .into(),
        ),
    }
}

/// Refuse a path that carries a parent-directory component, so the output
/// can never step out of the directory the caller asked for.
fn waveform_reject_parent_dir(path: &Path, label: &str) -> Result<(), String> {
    if path
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(format!("{label} {} contains '..'", path.display()));
    }
    Ok(())
}

/// Refuse an output folder that is a symlink or is not a directory.
fn waveform_check_output_folder(folder: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(folder) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(format!(
            "The output folder {} is a symlink; the editor refuses to write through a link",
            folder.display()
        )),
        Ok(metadata) if !metadata.is_dir() => Err(format!(
            "The output folder {} is not a directory",
            folder.display()
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("Cannot inspect {}: {error}", folder.display())),
    }
}

/// Resolve the output path the request and the settings name.
///
/// The output folder setting moves the file into the folder it names, and
/// the folder is made when it does not exist. The extension must name the
/// format the output is written in, so bytes never sit under a mismatched
/// container extension. A path carrying '..', a destination that is a
/// symlink, and a folder that is a symlink are all refused, and an output
/// that already exists is never silently overwritten.
fn waveform_output(
    x: &Value,
    settings: &WaveformSettings,
    source: &str,
) -> Result<PathBuf, String> {
    let output = field(x, "output")?;
    let named = Path::new(output);
    let file_name = named
        .file_name()
        .ok_or_else(|| format!("The output {output} names no file"))?;
    let destination = if settings.output_folder.is_empty() {
        named.to_path_buf()
    } else {
        Path::new(&settings.output_folder).join(file_name)
    };
    let expected = settings.format.as_str();
    let extension = destination
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase());
    let matches_extension = match expected {
        "m4a" => matches!(extension.as_deref(), Some("m4a") | Some("m4r")),
        "m4r" => extension.as_deref() == Some("m4r"),
        "wav" => extension.as_deref() == Some("wav"),
        "mp3" => extension.as_deref() == Some("mp3"),
        "flac" => extension.as_deref() == Some("flac"),
        "ogg" => extension.as_deref() == Some("ogg"),
        _ => false,
    };
    if !matches_extension {
        return Err(format!(
            "The output must name a {expected} file, because the output format is {expected}"
        ));
    }
    waveform_reject_parent_dir(named, "The output")?;
    if !settings.output_folder.is_empty() {
        let folder = Path::new(&settings.output_folder);
        waveform_reject_parent_dir(folder, "The output folder")?;
        waveform_check_output_folder(folder)?;
    }
    match std::fs::symlink_metadata(&destination) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(format!(
                "The output {} is a symlink; the editor refuses to write through a link",
                destination.display()
            ));
        }
        Ok(_) => return Err("The output must be a new path, distinct from the source".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", destination.display())),
    }
    if destination == Path::new(source) {
        return Err("The output must be a new path, distinct from the source".into());
    }
    if !settings.output_folder.is_empty() {
        std::fs::create_dir_all(&settings.output_folder)
            .map_err(|error| format!("{}: {error}", settings.output_folder))?;
    }
    Ok(destination)
}

/// Write edited sound to the output path in the exact container and codec requested.
///
/// - `wav`: genuine RIFF WAVE 32-bit IEEE float PCM.
/// - `m4a` / `m4r`: genuine ISO BMFF (`ftyp`/`moov`/`mdat`) carrying AAC-LC
///   (`mp4a`/`esds`) for standard AAC channel/rate layouts, or lossless ALAC
///   (`alac`) for extended channel counts (3/4/5/7/8) or rates outside AAC.
/// - `flac`: genuine RFC 9639 lossless FLAC (`fLaC` + `STREAMINFO` + MD5 + frames).
/// - `ogg`: genuine RFC 3533 Ogg container carrying RFC 9639 Ogg FLAC.
/// - `mp3`: genuine ISO/IEC 11172-3 / 13818-3 MPEG-1/2/2.5 Layer III stream.
fn waveform_write(
    destination: &Path,
    settings: &WaveformSettings,
    buffer: &AudioBuffer,
) -> Result<WaveformWritten, String> {
    if buffer.frames() == 0 {
        return Err("Nothing remained to write".into());
    }
    match settings.format.as_str() {
        "wav" => {
            let track = Soundtrack::new(
                buffer.sample_rate(),
                buffer.channels(),
                buffer.to_f32(),
            );
            write_wave(destination, &track, WaveFormat::Float32)
                .map_err(|error| error.to_string())?;
            Ok(WaveformWritten {
                container: "wav",
                codec: "pcm-float32",
                frames: buffer.frames(),
                sample_rate: buffer.sample_rate(),
                channels: buffer.channels(),
                duration_seconds: buffer.duration().as_secs_f64(),
            })
        }
        "m4a" | "m4r" => {
            let container = if settings.format == "m4r"
                || destination
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("m4r"))
            {
                "m4r"
            } else {
                "m4a"
            };
            let channels = buffer.channels();
            let track = if matches!(channels, 1 | 2 | 6) {
                match AacConfig::low_complexity(buffer.sample_rate(), channels) {
                    Ok(config) => {
                        let rounded = settings.aac_bitrate_kbps.round();
                        if !rounded.is_finite() || rounded < 1.0 || rounded > u32::MAX as f64 {
                            return Err("The AAC bitrate is out of range".into());
                        }
                        let bitrate = rounded as u32;
                        let encoder = AacEncoder::new(buffer.sample_rate(), channels as u16, bitrate);
                        let mut stream = AacPcmStream::new(encoder);
                        let pcm = buffer.to_i16();
                        let mut encoded = stream.push(&pcm);
                        encoded.extend(stream.finish());
                        Mp4AudioTrack::Aac {
                            frames: encoded.iter().map(|frame| frame.data.clone()).collect(),
                            config,
                        }
                    }
                    Err(_) => Mp4AudioTrack::Alac {
                        buffer: buffer.clone(),
                        block_frames: 4096,
                    },
                }
            } else if (1..=8).contains(&channels) {
                Mp4AudioTrack::Alac {
                    buffer: buffer.clone(),
                    block_frames: 4096,
                }
            } else {
                return Err(format!(
                    "M4A/M4R export supports 1 to 8 channels, not {channels}"
                ));
            };
            write_mp4(destination, &track)?;
            let (codec, frames) = match &track {
                Mp4AudioTrack::Aac { frames, .. } => ("aac-lc", frames.len() as u64 * 1024),
                Mp4AudioTrack::Alac { buffer, .. } => ("alac", buffer.frames()),
                Mp4AudioTrack::Pcm { buffer, .. } => ("pcm", buffer.frames()),
            };
            Ok(WaveformWritten {
                container,
                codec,
                frames,
                sample_rate: buffer.sample_rate(),
                channels,
                duration_seconds: frames as f64 / buffer.sample_rate() as f64,
            })
        }
        "flac" => {
            write_flac(destination, buffer)?;
            Ok(WaveformWritten {
                container: "flac",
                codec: "flac",
                frames: buffer.frames(),
                sample_rate: buffer.sample_rate(),
                channels: buffer.channels(),
                duration_seconds: buffer.duration().as_secs_f64(),
            })
        }
        "ogg" => {
            write_ogg_flac(destination, buffer)?;
            Ok(WaveformWritten {
                container: "ogg",
                codec: "ogg-flac",
                frames: buffer.frames(),
                sample_rate: buffer.sample_rate(),
                channels: buffer.channels(),
                duration_seconds: buffer.duration().as_secs_f64(),
            })
        }
        "mp3" => {
            let rounded = settings.aac_bitrate_kbps.round();
            if !rounded.is_finite() || rounded < 1.0 || rounded > u32::MAX as f64 {
                return Err("The bitrate is out of range".into());
            }
            let bitrate = rounded as u32;
            let encoded = build_mp3(buffer, bitrate)?;
            let held = walk_mp3_frames(&encoded)?;
            if held.is_empty() || !held.iter().all(|frame| frame.layer == 3) {
                return Err("MP3 encoder produced no valid MPEG Layer III frames".into());
            }
            std::fs::write(destination, &encoded)
                .map_err(|error| format!("{}: {error}", destination.display()))?;
            let audio_frames: u64 = held.iter().map(|frame| frame.samples as u64).sum();
            Ok(WaveformWritten {
                container: "mp3",
                codec: "mp3",
                frames: audio_frames,
                sample_rate: held[0].sample_rate,
                channels: held[0].channels,
                duration_seconds: audio_frames as f64 / held[0].sample_rate as f64,
            })
        }
        _ => Err(
            "The waveform editor writes wav, mp3, m4a, m4r, flac or ogg".into(),
        ),
    }
}

/// Exclude a leading Xing/Info/VBRI non-audio header frame when counting audio samples or duration.
fn waveform_mp3_audio_frames<'a>(bytes: &[u8], frames: &'a [Mp3Frame]) -> &'a [Mp3Frame] {
    if frames.len() > 1 && is_mp3_xing_or_vbri_frame(bytes, &frames[0]) {
        &frames[1..]
    } else {
        frames
    }
}

/// Write cut MPEG Layer III audio bytes to the output path.
fn waveform_write_mpeg(destination: &Path, cut: &Mp3Cut) -> Result<WaveformWritten, String> {
    let held = walk_mp3_frames(&cut.bytes)?;
    if held.is_empty() || !held.iter().all(|frame| frame.layer == 3) {
        return Err("MPEG output requires genuine MPEG Layer III frames".into());
    }
    std::fs::write(destination, &cut.bytes)
        .map_err(|error| format!("{}: {error}", destination.display()))?;
    let audio_only = waveform_mp3_audio_frames(&cut.bytes, &held);
    let audio_frames: u64 = audio_only.iter().map(|frame| frame.samples as u64).sum();
    Ok(WaveformWritten {
        container: "mp3",
        codec: "mpeg_audio",
        frames: audio_frames,
        sample_rate: audio_only[0].sample_rate,
        channels: audio_only[0].channels,
        duration_seconds: cut.duration.as_secs_f64(),
    })
}

/// The total time of an MPEG audio source.
fn waveform_mpeg_duration(bytes: &[u8], frames: &[Mp3Frame]) -> Duration {
    waveform_mp3_audio_frames(bytes, frames)
        .iter()
        .map(|frame| frame.duration())
        .sum()
}

/// Run the audio waveform editor over a real file.
///
/// The operation reads a real audio file, measures or edits it with the
/// waveform editor engine, and writes a real output file. The action names
/// the work: `analyze` measures the sound, `regions` finds where the sound
/// and the silence sit, `trim_silence` removes the silence, `cut` takes a
/// span of time, `ringtone` cuts the best window of the length asked for,
/// and `export` writes the sound in the format asked for.
pub fn audio_waveform_operation(x: &Value) -> Result<Value, String> {
    let action = field(x, "action")?;
    let source = field(x, "source")?;
    let source_path = Path::new(source);
    let settings = waveform_settings(x)?;
    let material = waveform_material(source_path)?;
    match action {
        "analyze" => {
            let mut result = json!({
                "operation": "audio_waveform",
                "action": action,
                "source": source,
            });
            match &material {
                WaveformMaterial::Decoded(buffer) => {
                    let report = measure(buffer)?;
                    result["carrier"] = json!("decoded");
                    result["sample_rate"] = json!(buffer.sample_rate());
                    result["channels"] = json!(buffer.channels());
                    result["sample_format"] = json!(format!("{:?}", buffer.format()));
                    result["frames"] = json!(buffer.frames());
                    result["duration_seconds"] = json!(buffer.duration().as_secs_f64());
                    result["measurement"] = json!({
                        "integrated_lufs": report.integrated_lufs,
                        "max_momentary_lufs": report.max_momentary_lufs,
                        "max_short_term_lufs": report.max_short_term_lufs,
                        "true_peak_dbfs": report.true_peak_dbfs,
                        "sample_peak_dbfs": report.sample_peak_dbfs,
                        "rms_dbfs": report.rms_dbfs,
                    });
                }
                WaveformMaterial::Mpeg(bytes) => {
                    let frames = walk_mp3_frames(bytes)?;
                    let audio_only = waveform_mp3_audio_frames(bytes, &frames);
                    let duration = waveform_mpeg_duration(bytes, &frames);
                    let audio_frames: u64 =
                        audio_only.iter().map(|frame| frame.samples as u64).sum();
                    result["carrier"] = json!("mpeg_audio");
                    result["sample_rate"] = json!(audio_only[0].sample_rate);
                    result["channels"] = json!(audio_only[0].channels);
                    result["frames"] = json!(audio_frames);
                    result["mp3_frames"] = json!(audio_only.len());
                    result["duration_seconds"] = json!(duration.as_secs_f64());
                    result["bytes"] = json!(bytes.len());
                }
            }
            Ok(result)
        }
        "regions" => {
            let buffer = waveform_decoded(&material)?.clone();
            let silence = SilenceSettings {
                threshold_dbfs: settings.threshold_db,
                minimum_silence_ms: settings.min_silence_ms,
                keep_margin_ms: settings.keep_padding_ms,
            };
            let region = Region::new(0, buffer.frames())?;
            let sound = sound_regions(&buffer, region, &silence)?;
            let kept = kept_regions(&buffer, region, &silence)?;
            let rate = buffer.sample_rate() as f64;
            let describe = |parts: &Vec<Region>| -> Vec<Value> {
                parts
                    .iter()
                    .map(|part| {
                        json!({
                            "start_seconds": part.start() as f64 / rate,
                            "end_seconds": part.end() as f64 / rate,
                            "duration_seconds": part.len() as f64 / rate,
                        })
                    })
                    .collect()
            };
            Ok(json!({
                "operation": "audio_waveform",
                "action": action,
                "source": source,
                "sample_rate": buffer.sample_rate(),
                "channels": buffer.channels(),
                "frames": buffer.frames(),
                "duration_seconds": buffer.duration().as_secs_f64(),
                "sound_regions": describe(&sound),
                "kept_regions": describe(&kept),
                "settings": {
                    "silence_threshold_db": settings.threshold_db,
                    "min_silence_ms": settings.min_silence_ms,
                    "keep_padding_ms": settings.keep_padding_ms,
                },
            }))
        }
        "trim_silence" => {
            let buffer = waveform_decoded(&material)?.clone();
            let silence = SilenceSettings {
                threshold_dbfs: settings.threshold_db,
                minimum_silence_ms: settings.min_silence_ms,
                keep_margin_ms: settings.keep_padding_ms,
            };
            let mut editor = WaveformEditor::new(buffer.clone())?;
            editor.trim_silence(0, &silence)?;
            let trimmed = editor.program()?;
            if trimmed.frames() == 0 {
                return Err(
                    "All audio fell below the silence threshold; nothing remained to write".into(),
                );
            }
            let removed = buffer.frames().saturating_sub(trimmed.frames());
            let destination = waveform_output(x, &settings, source)?;
            let written = waveform_write(&destination, &settings, &trimmed)?;
            let mut result = json!({
                "operation": "audio_waveform",
                "action": action,
                "source": source,
                "output": destination.to_string_lossy(),
                "removed_frames": removed,
                "removed_seconds": removed as f64 / buffer.sample_rate() as f64,
            });
            let detail = written.into_json();
            if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                for (key, value) in extra {
                    map.insert(key, value);
                }
            }
            Ok(result)
        }
        "cut" => {
            let start_seconds = number(x, "start_seconds", 0.0)?;
            if start_seconds < 0.0 {
                return Err("start_seconds must not be negative".into());
            }
            let end_seconds = match x.get("end_seconds") {
                Some(value) => Some(
                    value
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or_else(|| "Invalid end_seconds".to_string())?,
                ),
                None => None,
            };
            if let Some(end) = end_seconds {
                if end < 0.0 {
                    return Err("end_seconds must not be negative".into());
                }
                if end <= start_seconds {
                    return Err("The cut span must end after it starts".into());
                }
            }
            match &material {
                WaveformMaterial::Decoded(buffer) => {
                    let rate = buffer.sample_rate() as f64;
                    let total = buffer.frames() as f64 / rate;
                    if start_seconds >= total {
                        return Err("start_seconds is beyond the end of the source".into());
                    }
                    let end = end_seconds.unwrap_or(total);
                    if end > total + 1e-6 {
                        return Err("end_seconds exceeds the duration of the source".into());
                    }
                    if end <= start_seconds {
                        return Err("The cut span must end after it starts".into());
                    }
                    let first = (start_seconds * rate).round() as u64;
                    let last = (end.min(total) * rate).round() as u64;
                    if last <= first || last > buffer.frames() {
                        return Err("The cut span holds no time".into());
                    }
                    let region = Region::new(first, last)?;
                    let cut = buffer.slice(region)?;
                    let destination = waveform_output(x, &settings, source)?;
                    let written = waveform_write(&destination, &settings, &cut)?;
                    let mut result = json!({
                        "operation": "audio_waveform",
                        "action": action,
                        "source": source,
                        "output": destination.to_string_lossy(),
                        "start_seconds": first as f64 / rate,
                        "end_seconds": last as f64 / rate,
                    });
                    let detail = written.into_json();
                    if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                        for (key, value) in extra {
                            map.insert(key, value);
                        }
                    }
                    Ok(result)
                }
                WaveformMaterial::Mpeg(bytes) => {
                    if settings.format != "mp3" {
                        return Err(
                            "An MPEG audio source is cut frame-for-frame; the output format must be mp3"
                                .into(),
                        );
                    }
                    let frames = walk_mp3_frames(bytes)?;
                    let total = waveform_mpeg_duration(bytes, &frames).as_secs_f64();
                    if start_seconds >= total {
                        return Err("start_seconds is beyond the end of the source".into());
                    }
                    let end_val = end_seconds.unwrap_or(total);
                    if end_val > total + 1e-6 {
                        return Err("end_seconds exceeds the duration of the source".into());
                    }
                    if end_val <= start_seconds {
                        return Err("The cut span must end after it starts".into());
                    }
                    let start = Duration::try_from_secs_f64(start_seconds)
                        .map_err(|_| "start_seconds is out of range".to_string())?;
                    let end = Duration::try_from_secs_f64(end_val.min(total))
                        .map_err(|_| "end_seconds is out of range".to_string())?;
                    let cut = slice_mp3_frames(bytes, start, end)?;
                    let destination = waveform_output(x, &settings, source)?;
                    let written = waveform_write_mpeg(&destination, &cut)?;
                    let mut result = json!({
                        "operation": "audio_waveform",
                        "action": action,
                        "source": source,
                        "output": destination.to_string_lossy(),
                        "start_seconds": cut.start.as_secs_f64(),
                        "end_seconds": (cut.start + cut.duration).as_secs_f64(),
                    });
                    let detail = written.into_json();
                    if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                        for (key, value) in extra {
                            map.insert(key, value);
                        }
                    }
                    Ok(result)
                }
            }
        }
        "ringtone" => {
            if !(settings.ringtone_seconds.is_finite()
                && settings.ringtone_seconds > 0.0
                && settings.ringtone_seconds
                    <= crate::settings_registry::MAX_AUDIO_WAVEFORM_RINGTONE_SECONDS)
            {
                return Err(format!(
                    "The ringtone length must be greater than 0 and at most {:.0} seconds",
                    crate::settings_registry::MAX_AUDIO_WAVEFORM_RINGTONE_SECONDS
                ));
            }
            let target_duration = Duration::try_from_secs_f64(settings.ringtone_seconds)
                .map_err(|_| "Invalid ringtone_seconds".to_string())?;
            let start_seconds = match x.get("start_seconds") {
                Some(value) => Some(
                    value
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or_else(|| "Invalid start_seconds".to_string())?,
                ),
                None => None,
            };
            if let Some(start) = start_seconds {
                if start < 0.0 {
                    return Err("start_seconds must not be negative".into());
                }
            }
            match &material {
                WaveformMaterial::Decoded(buffer) => {
                    let total = buffer.frames() as f64 / buffer.sample_rate() as f64;
                    if let Some(start) = start_seconds {
                        if start >= total {
                            return Err("start_seconds is beyond the end of the source".into());
                        }
                        if start + settings.ringtone_seconds > total + 1e-6 {
                            return Err(
                                "start_seconds plus ringtone_seconds exceeds the duration of the source"
                                    .into(),
                            );
                        }
                    }
                    let start_dur = match start_seconds {
                        Some(start) => Some(
                            Duration::try_from_secs_f64(start)
                                .map_err(|_| "start_seconds is beyond the end of the source".to_string())?,
                        ),
                        None => None,
                    };
                    let ring = RingtoneSettings {
                        target_duration,
                        start: start_dur,
                    };
                    let window = choose_ringtone_window(buffer, &ring)?;
                    let region = Region::new(
                        window.start_frame,
                        window.start_frame + window.frames,
                    )?;
                    let cut = buffer.slice(region)?;
                    let destination = waveform_output(x, &settings, source)?;
                    let written = waveform_write(&destination, &settings, &cut)?;
                    let mut result = json!({
                        "operation": "audio_waveform",
                        "action": action,
                        "source": source,
                        "output": destination.to_string_lossy(),
                        "window": {
                            "start_seconds": window.start.as_secs_f64(),
                            "duration_seconds": window.duration.as_secs_f64(),
                        },
                    });
                    let detail = written.into_json();
                    if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                        for (key, value) in extra {
                            map.insert(key, value);
                        }
                    }
                    Ok(result)
                }
                WaveformMaterial::Mpeg(bytes) => {
                    if settings.format != "mp3" {
                        return Err(
                            "An MPEG audio source is cut frame-for-frame; the output format must be mp3"
                                .into(),
                        );
                    }
                    let frames = walk_mp3_frames(bytes)?;
                    let total = waveform_mpeg_duration(bytes, &frames).as_secs_f64();
                    if let Some(start) = start_seconds {
                        if start >= total {
                            return Err("start_seconds is beyond the end of the source".into());
                        }
                        if start + settings.ringtone_seconds > total + 1e-6 {
                            return Err(
                                "start_seconds plus ringtone_seconds exceeds the duration of the source"
                                    .into(),
                            );
                        }
                    }
                    let start_dur = match start_seconds {
                        Some(start) => Some(
                            Duration::try_from_secs_f64(start)
                                .map_err(|_| "start_seconds is beyond the end of the source".to_string())?,
                        ),
                        None => None,
                    };
                    let ring = RingtoneSettings {
                        target_duration,
                        start: start_dur,
                    };
                    let cut = cut_ringtone(bytes, &ring)?;
                    let destination = waveform_output(x, &settings, source)?;
                    let written = waveform_write_mpeg(&destination, &cut)?;
                    let mut result = json!({
                        "operation": "audio_waveform",
                        "action": action,
                        "source": source,
                        "output": destination.to_string_lossy(),
                        "window": {
                            "start_seconds": cut.start.as_secs_f64(),
                            "duration_seconds": cut.duration.as_secs_f64(),
                        },
                    });
                    let detail = written.into_json();
                    if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                        for (key, value) in extra {
                            map.insert(key, value);
                        }
                    }
                    Ok(result)
                }
            }
        }
        "export" => match &material {
            WaveformMaterial::Decoded(buffer) => {
                let destination = waveform_output(x, &settings, source)?;
                let written = waveform_write(&destination, &settings, buffer)?;
                let mut result = json!({
                    "operation": "audio_waveform",
                    "action": action,
                    "source": source,
                    "output": destination.to_string_lossy(),
                });
                let detail = written.into_json();
                if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                    for (key, value) in extra {
                        map.insert(key, value);
                    }
                }
                Ok(result)
            }
            WaveformMaterial::Mpeg(bytes) => {
                if settings.format != "mp3" {
                    return Err(
                        "An MPEG audio source is exported frame-for-frame; the output format must be mp3"
                            .into(),
                    );
                }
                let frames = walk_mp3_frames(bytes)?;
                let total = waveform_mpeg_duration(bytes, &frames);
                let cut = slice_mp3_frames(bytes, Duration::ZERO, total)?;
                let destination = waveform_output(x, &settings, source)?;
                let written = waveform_write_mpeg(&destination, &cut)?;
                let mut result = json!({
                    "operation": "audio_waveform",
                    "action": action,
                    "source": source,
                    "output": destination.to_string_lossy(),
                });
                let detail = written.into_json();
                if let (Some(map), Value::Object(extra)) = (result.as_object_mut(), detail) {
                    for (key, value) in extra {
                        map.insert(key, value);
                    }
                }
                Ok(result)
            }
        },
        _ => Err(format!(
            "Unknown action {action}; the waveform editor runs analyze, regions, trim_silence, cut, ringtone or export"
        )),
    }
}
