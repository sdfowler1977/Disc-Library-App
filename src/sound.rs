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
    let sound = read_wave(Path::new(path)).map_err(|e| e.to_string())?;
    if sound.frames() == 0 || sound.samples.iter().any(|v| !v.is_finite()) {
        return Err("Empty or nonfinite source".into());
    }
    Ok(sound)
}
fn second(x: &Value, first: &Soundtrack) -> Result<Soundtrack, String> {
    let sound = read_wave(Path::new(field(x, "second")?)).map_err(|e| e.to_string())?;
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
            use crate::audio_restoration::{AudioProgram, RestorationRack};
            let mut program =
                AudioProgram::new(input.sample_rate, input.channels).map_err(|e| e.to_string())?;
            for channel in 0..input.channels {
                program
                    .set_channel(
                        channel,
                        input.channel(channel).into_iter().map(f64::from).collect(),
                    )
                    .map_err(|e| e.to_string())?;
            }
            let mut rack = RestorationRack::new(Default::default()).map_err(|e| e.to_string())?;
            let report = rack.process(&mut program).map_err(|e| e.to_string())?;
            let mut samples = vec![0.0; input.samples.len()];
            for channel in 0..input.channels {
                for (frame, sample) in program
                    .channel(channel)
                    .map_err(|e| e.to_string())?
                    .iter()
                    .enumerate()
                {
                    samples[frame * input.channels + channel] = *sample as f32;
                }
            }
            save(
                x,
                &Soundtrack::new(input.sample_rate, input.channels, samples),
                json!({"clicks_repaired": report.clicks_repaired, "pops_repaired": report.pops_repaired}),
            )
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
