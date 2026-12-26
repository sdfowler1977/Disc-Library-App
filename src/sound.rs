//! File-backed studio audio operations. All processing uses the product's
//! pure-Rust audio/container decoders, encoders, and signal engines; inputs
//! and outputs support WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC,
//! OGG, Opus, MP4, MKV, MOV, and legacy media containers.
use crate::audio_io::{read_media, write_media, MediaProgram};
use crate::audio_mastering::{write_wave, Soundtrack, WaveFormat};
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::studio_audio_mixer::{
    AutomationCurve, AutomationLane, AutomationPoint, AutomationTarget, AuxFxKind, AuxFxSettings,
    Block, BusSettings, CompressorSettings, ComputeBackendPreference, ComputePolicy,
    DeEsserSettings, Destination, DownmixMode, DownmixSettings, DynamicEqBand, EqBand,
    EqChannelTarget, EqKind, EqPhaseMode, EqSettings, EqSlope, GateSettings, LfeDownmixPolicy,
    LimiterSettings, LoudnessReading, MixReport, Mixer, MixerTopology, MultibandSettings,
    PluginSlotSettings, Route, SidechainSettings, SpatialObjectSettings, SpeakerLayout,
    SpectralDynamicEqBand, Tap, TrackSettings, TransientShaperSettings, VcaGroupSettings,
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::path::Path;

fn field<'a>(x: &'a Value, key: &str) -> Result<&'a str, String> {
    let raw = x
        .get(key)
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| format!("Missing {key}"))?;
    if raw.chars().any(char::is_control) {
        return Err(format!("Invalid {key}: control characters are not allowed"));
    }
    Ok(raw)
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
fn bounded_number(
    x: &Value,
    key: &str,
    default: f64,
    min: f64,
    min_inclusive: bool,
    max: f64,
) -> Result<f64, String> {
    let n = number(x, key, default)?;
    let min_ok = if min_inclusive { n >= min } else { n > min };
    if !min_ok || n > max {
        let op = if min_inclusive { ">=" } else { ">" };
        return Err(format!("Invalid {key}: must be {op} {min} and <= {max}"));
    }
    Ok(n)
}
fn parse_limiter_timings(x: &Value) -> Result<(f64, f64, f64), String> {
    let attack_ms = number(x, "attack_ms", 1.0)?;
    let release_ms = number(x, "release_ms", 60.0)?;
    let lookahead_ms = number(x, "lookahead_ms", 5.0)?;
    if attack_ms <= 0.0 || release_ms <= 0.0 || lookahead_ms < 0.0 {
        return Err("Limiter timing must be positive".into());
    }
    if attack_ms > 1_000.0 {
        return Err("Invalid attack_ms: must be > 0 and <= 1000 ms".into());
    }
    if release_ms > 5_000.0 {
        return Err("Invalid release_ms: must be > 0 and <= 5000 ms".into());
    }
    if lookahead_ms > 250.0 {
        return Err("Invalid lookahead_ms: must be >= 0 and <= 250 ms".into());
    }
    Ok((attack_ms, release_ms, lookahead_ms))
}
fn parse_mastering_cleanup(x: &Value) -> Result<crate::audio_mastering::SpeechCleanup, String> {
    Ok(crate::audio_mastering::SpeechCleanup {
        rumble_cutoff: bounded_number(x, "rumble_cutoff_hz", 40.0, 0.0, false, 500.0)?,
        hum_frequency: bounded_number(x, "hum_frequency_hz", 50.0, 0.0, false, 500.0)?,
        hum_harmonics: 2,
        hum_resonance: 20.0,
        presence_frequency: bounded_number(x, "presence_frequency_hz", 3_000.0, 0.0, false, 20_000.0)?,
        presence_gain: bounded_number(x, "presence_gain_db", 2.0, -24.0, true, 24.0)?,
        click_threshold: bounded_number(x, "click_threshold", 0.02, 0.0, true, 1.0)?,
        gate_threshold: bounded_number(x, "gate_threshold", 0.001, 0.0, true, 1.0)?,
        gate_ratio: bounded_number(x, "gate_ratio", 2.0, 1.0, true, 100.0)?,
        gate_attack_ms: bounded_number(x, "gate_attack_ms", 5.0, 0.0, false, 1_000.0)?,
        gate_release_ms: bounded_number(x, "gate_release_ms", 120.0, 0.0, false, 5_000.0)?,
    })
}
fn validate_stem_bus_name(name: &str, ctx: &str) -> Result<(), String> {
    if name.trim().is_empty() || name != name.trim() {
        return Err(format!(
            "Invalid {ctx} name {name:?}: stem name must not be empty or have surrounding whitespace"
        ));
    }
    if name == "."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.chars().any(char::is_control)
    {
        return Err(format!(
            "Invalid {ctx} name {name:?}: stem name must be a plain file name without path separators"
        ));
    }
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err(format!(
            "Invalid {ctx} name {name:?}: stem name must be a plain file name"
        )),
    }
}
fn refuse_parent_dir_segments(path: &str, ctx: &str) -> Result<(), String> {
    if Path::new(path)
        .components()
        .any(|comp| matches!(comp, std::path::Component::ParentDir))
    {
        return Err(format!(
            "Invalid {ctx} path {path:?}: '..' segments are not accepted"
        ));
    }
    Ok(())
}
fn validate_new_output_path(output: &str, sources: &[&str]) -> Result<(), String> {
    refuse_parent_dir_segments(output, "output")?;
    let destination = Path::new(output);
    if destination.exists() || destination.symlink_metadata().is_ok() {
        return Err("Output must be a new path, distinct from the sources".into());
    }
    let norm_out = normalize_collision_path(destination);
    for src in sources {
        if *src == output || normalize_collision_path(Path::new(src)) == norm_out {
            return Err("Output must be a new path, distinct from the sources".into());
        }
    }
    Ok(())
}
fn normalize_collision_path(path: &Path) -> std::path::PathBuf {
    if let Ok(canon) = path.canonicalize() {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_default()
            .join(path)
    };
    let mut lex = std::path::PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                let _ = lex.pop();
            }
            other => lex.push(other.as_os_str()),
        }
    }
    if let (Some(parent), Some(file_name)) = (lex.parent(), lex.file_name()) {
        if let Ok(canon_parent) = parent.canonicalize() {
            return canon_parent.join(file_name);
        }
    }
    lex
}
fn parse_route_buses(x: &Value) -> Result<(Vec<BusSettings>, Vec<String>, usize), String> {
    use crate::studio_audio_mixer::Destination;
    let bus_requests: Vec<&Value> = match x.get("buses") {
        None => Vec::new(),
        Some(val) => val
            .as_array()
            .ok_or("buses must be an array")?
            .iter()
            .collect(),
    };
    let mut bus_specs: Vec<BusSettings> = Vec::new();
    let mut bus_names: Vec<String> = Vec::new();
    let mut output_buses = 0usize;
    if bus_requests.is_empty() {
        bus_specs.push(BusSettings {
            name: "master".to_owned(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
            ..BusSettings::default()
        });
        bus_names.push("master".to_owned());
        output_buses += 1;
    } else {
        let mut seen_names = std::collections::BTreeSet::new();
        for (index, bus) in bus_requests.iter().enumerate() {
            let ctx = format!("buses[{index}]");
            if !bus.is_object() {
                return Err(format!("{ctx} must be a JSON object"));
            }
            let name = match bus.get("name") {
                None => format!("bus-{}", index + 1),
                Some(v) => {
                    let s = v
                        .as_str()
                        .ok_or_else(|| format!("Invalid {ctx} name: expected text"))?;
                    validate_stem_bus_name(s, &ctx)?;
                    s.to_owned()
                }
            };
            validate_stem_bus_name(&name, &ctx)?;
            if !seen_names.insert(name.clone()) {
                return Err(format!(
                    "Duplicate bus name {name:?} in {ctx}; bus names must be distinct"
                ));
            }
            let channels = optional_usize(bus, "channels", &ctx)?.unwrap_or(2);
            if !(1..=8).contains(&channels) {
                return Err(format!("{ctx} channels must be between 1 and 8"));
            }
            let destination = match optional_str(bus, "destination")? {
                None | Some("output") => Destination::Output,
                Some("monitor") => Destination::Monitor,
                Some(other) => return Err(format!("{ctx} has an unknown destination {other:?}")),
            };
            let gain_db = optional_f64(bus, "gain_db", 0.0, &ctx)?;
            let mute = optional_bool(bus, "mute", false)
                .map_err(|_| format!("Invalid {ctx} mute: expected boolean"))?;
            if !gain_db.is_finite() || gain_db.abs() > 24.0 {
                return Err(format!("{ctx} gain is outside +/- 24 dB"));
            }
            bus_specs.push(BusSettings {
                name: name.clone(),
                destination,
                channels,
                gain_db,
                mute,
                ..BusSettings::default()
            });
            if destination == Destination::Output {
                output_buses += 1;
            }
            bus_names.push(name);
        }
    }
    if output_buses == 0 {
        return Err("The routing needs at least one output bus".into());
    }
    Ok((bus_specs, bus_names, output_buses))
}

/// Validate saved `operation_defaults` for `audio_loudness`, `audio_mastering`,
/// and `audio_route` using the exact runtime field types, choices, and ranges.
pub(crate) fn validate_saved_audio_operation_defaults(
    name: &str,
    values: &serde_json::Map<String, Value>,
) -> Result<(), String> {
    let x = Value::Object(values.clone());
    match name {
        "audio_loudness" => {
            let parsed_fmt = match optional_str(&x, "format")? {
                Some(raw) => AudioFormat::parse_option(raw)?,
                None => None,
            };
            let bitrate_opt = bitrate_from_input(&x)?;
            if let Some(br) = bitrate_opt {
                if let Some(fmt) = parsed_fmt {
                    fmt.validate_bitrate_kbps(br, None, true)?;
                } else if !(16..=2304).contains(&br) {
                    return Err(format!(
                        "Invalid bitrate_kbps {br}: must be between 16 and 2304 kbps"
                    ));
                }
            }
            let track_opt = optional_usize(&x, "track", "audio_loudness")?;
            let downmix = optional_bool(&x, "downmix", false)?;
            if track_opt.is_some() && downmix {
                return Err(
                    "Cannot combine explicit track selection (`track`) with `downmix`".into(),
                );
            }
            let _ = sound_level(&x, "target_lufs", -23.0)?;
            let _ = sound_level(&x, "ceiling_db", -1.0)?;
            let _ = optional_bool(&x, "dialogue", true)?;
            let _ = optional_bool(&x, "limit", true)?;
            let _ = parse_limiter_timings(&x)?;
            Ok(())
        }
        "audio_mastering" => {
            let parsed_fmt = match optional_str(&x, "format")? {
                Some(raw) => AudioFormat::parse_option(raw)?,
                None => None,
            };
            let arrangement = optional_str(&x, "arrangement")?.unwrap_or("source");
            let out_ch = match arrangement {
                "source" => None,
                "mono" => Some(1),
                "stereo" => Some(2),
                "surround_five" => Some(6),
                "surround_seven" => Some(8),
                other => return Err(format!("Unknown arrangement {other}")),
            };
            let low_frequency = optional_str(&x, "low_frequency")?.unwrap_or("drop");
            match low_frequency {
                "drop" | "to_surround" | "to_front" => {}
                other => return Err(format!("Unknown low_frequency {other}")),
            }
            let bitrate_opt = bitrate_from_input(&x)?;
            if let Some(br) = bitrate_opt {
                if let Some(fmt) = parsed_fmt {
                    fmt.validate_bitrate_kbps(br, out_ch, true)?;
                } else if !(16..=2304).contains(&br) {
                    return Err(format!(
                        "Invalid bitrate_kbps {br}: must be between 16 and 2304 kbps"
                    ));
                }
            }
            let track_opt = optional_usize(&x, "track", "audio_mastering")?;
            let downmix = optional_bool(&x, "downmix", false)?;
            if track_opt.is_some() && downmix {
                return Err(
                    "Cannot combine explicit track selection (`track`) with `downmix`".into(),
                );
            }
            let _ = sound_level(&x, "target_lufs", -16.0)?;
            let _ = sound_level(&x, "ceiling_db", -1.0)?;
            let _ = optional_bool(&x, "limit", true)?;
            let _ = optional_bool(&x, "cleanup", true)?;
            let _ = parse_mastering_cleanup(&x)?;
            Ok(())
        }
        "audio_route" => {
            let parsed_fmt = match optional_str(&x, "format")? {
                Some(raw) => AudioFormat::parse_option(raw)?,
                None => None,
            };
            let parsed_stem_fmt = match optional_str(&x, "stem_format")? {
                Some(raw) => AudioFormat::parse_option(raw)?,
                None => None,
            };
            let track_opt = optional_usize(&x, "track", "audio_route")?;
            let downmix = optional_bool(&x, "downmix", false)?;
            if track_opt.is_some() && downmix {
                return Err(
                    "Cannot combine explicit track selection (`track`) with `downmix`".into(),
                );
            }
            let (bus_specs, _, _) = parse_route_buses(&x)?;
            let bitrate_opt = bitrate_from_input(&x)?;
            if let Some(br) = bitrate_opt {
                if !(16..=2304).contains(&br) {
                    return Err(format!(
                        "Invalid bitrate_kbps {br}: must be between 16 and 2304 kbps"
                    ));
                }
                if let Some(fmt) = parsed_fmt {
                    if fmt.uses_lossy_bitrate() {
                        let out_ch = bus_specs
                            .iter()
                            .filter(|b| {
                                b.destination == crate::studio_audio_mixer::Destination::Output
                            })
                            .map(|b| b.channels)
                            .max();
                        fmt.validate_bitrate_kbps(br, out_ch, true)?;
                    } else if !parsed_stem_fmt.as_ref().unwrap_or(&fmt).uses_lossy_bitrate() {
                        fmt.validate_bitrate_kbps(br, None, true)?;
                    }
                }
                if let Some(sfmt) = parsed_stem_fmt {
                    if sfmt.uses_lossy_bitrate() {
                        for spec in &bus_specs {
                            sfmt.validate_bitrate_kbps(br, Some(spec.channels), true)?;
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
fn sound_level(x: &Value, key: &str, default: f64) -> Result<f64, String> {
    let n = number(x, key, default)?;
    crate::settings_registry::Rule::SoundLevel
        .check(
            crate::settings_registry::ValueType::Float,
            &crate::settings_registry::SettingValue::Float(n),
        )
        .map_err(|e| format!("Invalid {key}: {e}"))?;
    Ok(n)
}
fn optional_bool(x: &Value, key: &str, default: bool) -> Result<bool, String> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("Invalid {key}: expected boolean")),
    }
}
fn optional_str<'a>(x: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match x.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("Invalid {key}: expected text")),
    }
}
fn optional_usize(x: &Value, key: &str, context: &str) -> Result<Option<usize>, String> {
    match x.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("Invalid {context} {key}: expected non-negative integer")),
    }
}
fn optional_f64(x: &Value, key: &str, default: f64, context: &str) -> Result<f64, String> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("Invalid {context} {key}: expected number"))?;
            if n.is_finite() {
                Ok(n)
            } else {
                Err(format!("Invalid {context} {key}: expected finite number"))
            }
        }
    }
}
fn source(x: &Value) -> Result<Soundtrack, String> {
    let path = field(x, "source")?;
    refuse_parent_dir_segments(path, "source")?;
    let program = read_media(Path::new(path))?;
    if program.audio.len() > 1 {
        return Err(format!(
            "Source carries {} audio tracks; single-stream operation refuses to silently drop secondary tracks",
            program.audio.len()
        ));
    }
    let sound = program
        .audio
        .into_iter()
        .next()
        .ok_or("Source has no audio")?;
    if sound.frames() == 0 || sound.samples.iter().any(|v| !v.is_finite()) {
        return Err("Empty or nonfinite source".into());
    }
    Ok(sound)
}
fn second(x: &Value, first: &Soundtrack) -> Result<Soundtrack, String> {
    let path = field(x, "second")?;
    refuse_parent_dir_segments(path, "second")?;
    let program = read_media(Path::new(path))?;
    if program.audio.len() > 1 {
        return Err(format!(
            "Second source carries {} audio tracks; single-stream operation refuses to silently drop secondary tracks",
            program.audio.len()
        ));
    }
    let sound = program
        .audio
        .into_iter()
        .next()
        .ok_or("Second source has no audio")?;
    if sound.sample_rate != first.sample_rate
        || sound.channels != first.channels
        || sound.frames() == 0
    {
        return Err("Second source must have matching rate and channels and nonzero frames".into());
    }
    Ok(sound)
}
fn bitrate_from_input(x: &Value) -> Result<Option<u32>, String> {
    match x.get("bitrate_kbps") {
        None => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "Invalid bitrate_kbps: expected positive integer".to_owned())?;
            if n == 0 {
                return Err("Invalid bitrate_kbps: bitrate_kbps must be greater than 0".into());
            }
            Ok(Some(n))
        }
    }
}
fn downmix_soundtracks(tracks: &[Soundtrack]) -> Result<Soundtrack, String> {
    if tracks.is_empty() {
        return Err("Source has no audio".into());
    }
    if tracks.len() == 1 {
        return Ok(tracks[0].clone());
    }
    let target_rate = tracks[0].sample_rate;
    let target_channels = tracks
        .iter()
        .map(|t| t.channels)
        .max()
        .unwrap_or(2)
        .clamp(1, 8);
    let resampled: Vec<(usize, Vec<f32>)> = tracks
        .iter()
        .map(|tr| {
            let ch = tr.channels.clamp(1, 8);
            let samples = if tr.sample_rate != target_rate {
                disc_library::audio_codecs::resample_f32(
                    &tr.samples,
                    tr.channels,
                    tr.sample_rate,
                    target_rate,
                )
            } else {
                tr.samples.clone()
            };
            (ch, samples)
        })
        .collect();
    let max_frames = resampled
        .iter()
        .map(|(ch, s)| s.len() / ch.max(&1))
        .max()
        .unwrap_or(0);
    if max_frames == 0 {
        return Err("Empty soundtrack in multi-track downmix".into());
    }
    let mut mixer = Mixer::new(target_rate);
    let bus = mixer
        .add_bus(BusSettings {
            name: "downmix".to_owned(),
            channels: target_channels,
            ..Default::default()
        })
        .map_err(|e| e.to_string())?;
    let headroom_db = -10.0 * (tracks.len() as f64).log10();
    let mut blocks = Vec::with_capacity(resampled.len());
    for (idx, (ch, mut samples)) in resampled.into_iter().enumerate() {
        mixer
            .add_track(TrackSettings {
                name: format!("track-{}", idx + 1),
                channels: ch,
                gain_db: headroom_db,
                routes: vec![Route::post_fader(bus, 0.0)],
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;
        samples.resize(max_frames * ch, 0.0);
        blocks.push(Block::new(ch, samples).map_err(|e| e.to_string())?);
    }
    let report = mixer.mix(&blocks).map_err(|e| e.to_string())?;
    let mut mixed = Soundtrack::new(
        target_rate,
        report.output.channels(),
        report.output.samples().to_vec(),
    );
    mixed.language = tracks[0].language;
    mixed.name = if tracks[0].name.is_empty() {
        "Downmix".to_owned()
    } else {
        tracks[0].name.clone()
    };
    Ok(mixed)
}
fn resolve_operation_tracks(
    mut tracks: Vec<Soundtrack>,
    track_opt: Option<usize>,
    downmix: bool,
    out_fmt: AudioFormat,
) -> Result<Vec<Soundtrack>, String> {
    if track_opt.is_some() && downmix {
        return Err("Cannot combine explicit track selection (`track`) with `downmix`".into());
    }
    if tracks.is_empty() {
        return Err("Source has no audio".into());
    }
    if let Some(idx) = track_opt {
        if idx >= tracks.len() {
            return Err(format!(
                "Source does not have audio track {idx} (source carries {} track(s))",
                tracks.len()
            ));
        }
        return Ok(vec![tracks.swap_remove(idx)]);
    }
    if downmix {
        if tracks.len() <= 1 {
            return Ok(tracks);
        }
        return Ok(vec![downmix_soundtracks(&tracks)?]);
    }
    if !out_fmt.supports_multi_track() && tracks.len() > 1 {
        return Err(format!(
            "Output format '{}' supports only 1 audio stream, but source has {} audio tracks; choose a multi-track container (mkv, mp4, mov, m4a, alac, ogg, opus), select a single track (`track`), or set `downmix` to true",
            out_fmt.extension(),
            tracks.len()
        ));
    }
    Ok(tracks)
}
fn save_program_with_bitrate(
    x: &Value,
    program: &MediaProgram,
    extra_sources: &[&str],
    bitrate_kbps: u32,
    detail: Value,
) -> Result<Value, String> {
    let primary = program.audio.first().ok_or("Invalid output audio")?;
    if primary.frames() == 0 || primary.samples.iter().any(|v| !v.is_finite()) {
        return Err("Invalid output audio".into());
    }
    let path = field(x, "output")?;
    let mut all_sources: Vec<&str> = extra_sources.to_vec();
    for key in ["source", "second"] {
        if let Some(s) = x[key].as_str() {
            all_sources.push(s);
        }
    }
    validate_new_output_path(path, &all_sources)?;
    let destination = Path::new(path);
    let format_opt = x.get("format").and_then(Value::as_str);
    let receipt = write_media(destination, program, format_opt, bitrate_kbps)?;
    Ok(json!({
        "output": path,
        "format": receipt.format.extension(),
        "frames": primary.frames(),
        "channels": primary.channels,
        "sample_rate": primary.sample_rate,
        "audio_tracks": receipt.audio_tracks,
        "video_preserved": receipt.video_preserved,
        "detail": detail,
    }))
}
fn save_program(
    x: &Value,
    program: &MediaProgram,
    extra_sources: &[&str],
    detail: Value,
) -> Result<Value, String> {
    let path = field(x, "output")?;
    let format_opt = x.get("format").and_then(Value::as_str);
    let out_fmt = AudioFormat::resolve_output(Path::new(path), format_opt)?;
    let bitrate_opt = bitrate_from_input(x)?;
    if let Some(br) = bitrate_opt {
        for tr in &program.audio {
            out_fmt.validate_bitrate_kbps(br, Some(tr.channels), true)?;
        }
        if program.audio.is_empty() {
            out_fmt.validate_bitrate_kbps(br, None, true)?;
        }
    }
    let out_bitrate = if out_fmt.uses_lossy_bitrate() {
        bitrate_opt.unwrap_or(0)
    } else {
        0
    };
    save_program_with_bitrate(x, program, extra_sources, out_bitrate, detail)
}
fn save(x: &Value, sound: &Soundtrack, detail: Value) -> Result<Value, String> {
    save_program(x, &MediaProgram::audio_only(vec![sound.clone()]), &[], detail)
}
fn band(x: &Value) -> Result<EqBand, String> {
    let kind_str = x.get("kind").and_then(Value::as_str).unwrap_or("peaking");
    let kind = EqKind::parse(kind_str).ok_or("Unknown EQ kind")?;
    let frequency_hz = number(x, "frequency_hz", 1000.0)?;
    let gain_db = number(x, "gain_db", 0.0)?;
    let q = number(x, "q", 1.0)?;
    if frequency_hz <= 0.0 || q <= 0.0 {
        return Err("EQ frequency and Q must be positive".into());
    }
    let channel = match x.get("channel") {
        None | Some(Value::Null) => EqChannelTarget::Stereo,
        Some(v) => v
            .as_str()
            .and_then(EqChannelTarget::parse)
            .ok_or("Unknown EQ band channel target")?,
    };
    Ok(EqBand {
        kind,
        frequency_hz,
        gain_db,
        q,
        channel,
    })
}

fn parse_slope(value: &Value, key: &str) -> Result<EqSlope, String> {
    if let Some(n) = value.as_u64() {
        return EqSlope::from_db_per_octave(n)
            .ok_or_else(|| format!("Invalid {key}: expected 6..96, fractional 3..144 dB/oct, or brickwall"));
    }
    if let Some(f) = value.as_f64() {
        return EqSlope::from_db_per_octave_f64(f)
            .ok_or_else(|| format!("Invalid {key}: expected 6..96, fractional 3..144 dB/oct, or brickwall"));
    }
    if let Some(s) = value.as_str() {
        if let Some(slope) = EqSlope::parse_str(s) {
            return Ok(slope);
        }
    }
    Err(format!(
        "Invalid {key}: expected 6, 12, 18, 24, 30, 36, 48, 72, 96, fractional dB/oct, or brickwall"
    ))
}

fn parse_eq_phase_mode(value: &Value, key: &str) -> Result<EqPhaseMode, String> {
    let raw = value
        .as_str()
        .ok_or_else(|| format!("Invalid {key}: expected zero_latency, natural_phase, or linear_phase"))?;
    EqPhaseMode::parse(raw).ok_or_else(|| format!("Unknown {key} {raw:?}"))
}

fn parse_linear_phase_taps(value: &Value, key: &str) -> Result<usize, String> {
    let taps = value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key}: expected positive integer taps (65..=2049)"))?;
    if !(65..=2049).contains(&taps) {
        return Err(format!("Invalid {key}: must be between 65 and 2049 taps"));
    }
    Ok(if taps % 2 == 0 { taps + 1 } else { taps })
}

fn map_number(
    map: &serde_json::Map<String, Value>,
    key: &str,
    default: f64,
) -> Result<f64, String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn map_bool(
    map: &serde_json::Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value.as_bool().ok_or_else(|| format!("Invalid {key}")),
    }
}

fn parse_bands(value: &Value) -> Result<Vec<EqBand>, String> {
    value
        .as_array()
        .ok_or("eq_bands must be an array")?
        .iter()
        .map(band)
        .collect()
}

fn optional_hz(value: &Value, key: &str) -> Result<Option<f64>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        _ => {
            let hz = value.as_f64().ok_or_else(|| format!("Invalid {key}"))?;
            if !hz.is_finite() || hz < 0.0 {
                return Err(format!("Invalid {key}"));
            }
            if hz == 0.0 {
                Ok(None)
            } else {
                Ok(Some(hz))
            }
        }
    }
}

fn apply_eq_value(value: &Value, eq: &mut EqSettings) -> Result<(), String> {
    if value.is_array() {
        eq.bands = parse_bands(value)?;
        return Ok(());
    }
    let map = value.as_object().ok_or("eq must be an object or an array")?;
    if let Some(bands) = map.get("bands") {
        eq.bands = parse_bands(bands)?;
    }
    for key in ["high_pass_hz", "highpass_hz", "high_pass"] {
        if let Some(value) = map.get(key) {
            eq.high_pass_hz = optional_hz(value, key)?;
            break;
        }
    }
    if let Some(value) = map.get("high_pass_slope") {
        if !value.is_null() {
            eq.high_pass_slope = parse_slope(value, "high_pass_slope")?;
        }
    }
    for key in ["low_pass_hz", "lowpass_hz", "low_pass"] {
        if let Some(value) = map.get(key) {
            eq.low_pass_hz = optional_hz(value, key)?;
            break;
        }
    }
    if let Some(value) = map.get("low_pass_slope") {
        if !value.is_null() {
            eq.low_pass_slope = parse_slope(value, "low_pass_slope")?;
        }
    }
    if let Some(value) = map.get("phase_mode") {
        if !value.is_null() {
            eq.phase_mode = parse_eq_phase_mode(value, "phase_mode")?;
        }
    }
    if let Some(value) = map.get("linear_phase_taps") {
        if !value.is_null() {
            eq.linear_phase_taps = parse_linear_phase_taps(value, "linear_phase_taps")?;
        }
    }
    Ok(())
}

fn apply_eq_fields(x: &Value, eq: &mut EqSettings) -> Result<(), String> {
    if let Some(value) = x.get("eq") {
        if !value.is_null() {
            apply_eq_value(value, eq)?;
        }
    }
    if let Some(value) = x.get("eq_bands") {
        eq.bands = parse_bands(value)?;
    }
    for key in ["eq_high_pass_hz", "high_pass_hz", "highpass_hz", "high_pass"] {
        if let Some(value) = x.get(key) {
            eq.high_pass_hz = optional_hz(value, key)?;
            break;
        }
    }
    for key in ["eq_high_pass_slope", "high_pass_slope"] {
        if let Some(value) = x.get(key) {
            if !value.is_null() {
                eq.high_pass_slope = parse_slope(value, key)?;
            }
            break;
        }
    }
    for key in ["eq_low_pass_hz", "low_pass_hz", "lowpass_hz", "low_pass"] {
        if let Some(value) = x.get(key) {
            eq.low_pass_hz = optional_hz(value, key)?;
            break;
        }
    }
    for key in ["eq_low_pass_slope", "low_pass_slope"] {
        if let Some(value) = x.get(key) {
            if !value.is_null() {
                eq.low_pass_slope = parse_slope(value, key)?;
            }
            break;
        }
    }
    for key in ["eq_phase_mode", "phase_mode"] {
        if let Some(value) = x.get(key) {
            if !value.is_null() {
                eq.phase_mode = parse_eq_phase_mode(value, key)?;
            }
            break;
        }
    }
    for key in ["eq_linear_phase_taps", "linear_phase_taps"] {
        if let Some(value) = x.get(key) {
            if !value.is_null() {
                eq.linear_phase_taps = parse_linear_phase_taps(value, key)?;
            }
            break;
        }
    }
    Ok(())
}

fn merge_gate(
    value: &Value,
    base: Option<GateSettings>,
) -> Result<Option<GateSettings>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(base.unwrap_or_default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut settings = base.unwrap_or_default();
            settings.threshold_db = map_number(map, "threshold_db", settings.threshold_db)?;
            settings.hysteresis_db = map_number(map, "hysteresis_db", settings.hysteresis_db)?;
            settings.hold_ms = map_number(map, "hold_ms", settings.hold_ms)?;
            settings.attack_ms = map_number(map, "attack_ms", settings.attack_ms)?;
            settings.release_ms = map_number(map, "release_ms", settings.release_ms)?;
            if let Some(range) = map.get("range_db") {
                settings.range_db = if range.is_null() {
                    f64::NEG_INFINITY
                } else {
                    let db = range
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or("Invalid range_db")?;
                    -db.abs()
                };
            }
            let lookahead = map_number(map, "lookahead_ms", settings.lookahead_ms)?;
            if lookahead < 0.0 {
                return Err("Invalid lookahead_ms".into());
            }
            settings.lookahead_ms = lookahead;
            Ok(Some(settings))
        }
        _ => Err("Invalid gate".into()),
    }
}

fn merge_sidechain(
    value: &Value,
    base: Option<SidechainSettings>,
) -> Result<Option<SidechainSettings>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(base.unwrap_or_default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut settings = base.unwrap_or_default();
            if let Some(track) = map.get("source_track").or_else(|| map.get("key_track")) {
                settings.source_track = track
                    .as_u64()
                    .and_then(|index| usize::try_from(index).ok())
                    .ok_or("Invalid source_track")?;
            }
            settings.threshold_db = map_number(map, "threshold_db", settings.threshold_db)?;
            settings.ratio = map_number(map, "ratio", settings.ratio)?;
            let depth = map
                .get("depth_db")
                .or_else(|| map.get("duck_db"))
                .map(|value| {
                    value
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or("Invalid depth_db")
                })
                .transpose()?;
            if let Some(depth) = depth {
                settings.depth_db = depth;
            }
            settings.attack_ms = map_number(map, "attack_ms", settings.attack_ms)?;
            settings.release_ms = map_number(map, "release_ms", settings.release_ms)?;
            if let Some(hpf) = map.get("key_hpf_hz") {
                settings.key_hpf_hz = optional_hz(hpf, "key_hpf_hz")?;
            }
            Ok(Some(settings))
        }
        _ => Err("Invalid sidechain".into()),
    }
}

fn merge_compressor(
    value: &Value,
    base: Option<CompressorSettings>,
) -> Result<Option<CompressorSettings>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(base.unwrap_or_default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut settings = base.unwrap_or_default();
            settings.threshold_db = map_number(map, "threshold_db", settings.threshold_db)?;
            settings.ratio = map_number(map, "ratio", settings.ratio)?;
            settings.attack_ms = map_number(map, "attack_ms", settings.attack_ms)?;
            settings.release_ms = map_number(map, "release_ms", settings.release_ms)?;
            settings.makeup_db = map_number(map, "makeup_db", settings.makeup_db)?;
            settings.knee_db = map_number(map, "knee_db", settings.knee_db)?;
            let rms_ms = map_number(map, "rms_ms", settings.rms_ms)?;
            if rms_ms < 0.0 {
                return Err("Invalid rms_ms".into());
            }
            settings.rms_ms = rms_ms;
            let mix = map_number(map, "mix", settings.mix)?;
            if !(0.0..=1.0).contains(&mix) {
                return Err("compressor mix must be between 0 and 1".into());
            }
            settings.mix = mix;
            settings.auto_makeup = map_bool(map, "auto_makeup", settings.auto_makeup)?;
            if let Some(hpf) = map.get("sidechain_hpf_hz") {
                settings.sidechain_hpf_hz = optional_hz(hpf, "sidechain_hpf_hz")?;
            }
            if let Some(sidechain) = map.get("sidechain") {
                settings.sidechain = merge_sidechain(sidechain, settings.sidechain)?;
            }
            Ok(Some(settings))
        }
        _ => Err("Invalid compressor".into()),
    }
}

fn merge_de_esser(
    value: &Value,
    base: Option<DeEsserSettings>,
) -> Result<Option<DeEsserSettings>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(base.unwrap_or_default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut settings = base.unwrap_or_default();
            settings.frequency_hz = map_number(map, "frequency_hz", settings.frequency_hz)?;
            settings.q = map_number(map, "q", settings.q)?;
            settings.threshold_db = map_number(map, "threshold_db", settings.threshold_db)?;
            settings.ratio = map_number(map, "ratio", settings.ratio)?;
            settings.attack_ms = map_number(map, "attack_ms", settings.attack_ms)?;
            settings.release_ms = map_number(map, "release_ms", settings.release_ms)?;
            settings.max_reduction_db =
                map_number(map, "max_reduction_db", settings.max_reduction_db)?;
            settings.split_hz = map_number(map, "split_hz", settings.split_hz)?;
            settings.listen = map_bool(map, "listen", settings.listen)?;
            settings.wideband = map_bool(map, "wideband", settings.wideband)?;
            Ok(Some(settings))
        }
        _ => Err("Invalid de_esser".into()),
    }
}

fn merge_limiter(
    value: &Value,
    base: Option<LimiterSettings>,
) -> Result<Option<LimiterSettings>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(base.unwrap_or_default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut settings = base.unwrap_or_default();
            settings.ceiling_db = map_number(map, "ceiling_db", settings.ceiling_db)?;
            settings.lookahead_ms = map_number(map, "lookahead_ms", settings.lookahead_ms)?;
            settings.attack_ms = map_number(map, "attack_ms", settings.attack_ms)?;
            settings.release_ms = map_number(map, "release_ms", settings.release_ms)?;
            Ok(Some(settings))
        }
        _ => Err("Invalid limiter".into()),
    }
}

fn parse_dynamic_eq(value: &Value) -> Result<Vec<DynamicEqBand>, String> {
    let entries = value
        .as_array()
        .ok_or("dynamic_eq must be an array")?;
    let mut bands = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = entry
            .as_object()
            .ok_or("dynamic_eq band must be an object")?;
        let mut band = DynamicEqBand::default();
        band.frequency_hz = map_number(map, "frequency_hz", band.frequency_hz)?;
        band.q = map_number(map, "q", band.q)?;
        if band.frequency_hz <= 0.0 || band.q <= 0.0 {
            return Err("dynamic_eq frequency_hz and q must be positive".into());
        }
        band.threshold_db = map_number(map, "threshold_db", band.threshold_db)?;
        band.ratio = map_number(map, "ratio", band.ratio)?;
        if band.ratio < 1.0 {
            return Err("dynamic_eq ratio must be at least 1".into());
        }
        band.range_db = map_number(map, "range_db", band.range_db)?;
        band.attack_ms = map_number(map, "attack_ms", band.attack_ms)?;
        band.release_ms = map_number(map, "release_ms", band.release_ms)?;
        if let Some(ch) = map.get("channel") {
            if !ch.is_null() {
                band.channel = ch
                    .as_str()
                    .and_then(EqChannelTarget::parse)
                    .ok_or("Unknown dynamic_eq channel target")?;
            }
        }
        bands.push(band);
    }
    Ok(bands)
}

fn parse_spectral_dynamic_eq(value: &Value) -> Result<Vec<SpectralDynamicEqBand>, String> {
    let entries = value
        .as_array()
        .ok_or("spectral_dynamic_eq must be an array")?;
    let mut bands = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = entry
            .as_object()
            .ok_or("spectral_dynamic_eq band must be an object")?;
        let mut band = SpectralDynamicEqBand::default();
        band.frequency_hz = map_number(map, "frequency_hz", band.frequency_hz)?;
        band.q = map_number(map, "q", band.q)?;
        if band.frequency_hz <= 0.0 || band.q <= 0.0 {
            return Err("spectral_dynamic_eq frequency_hz and q must be positive".into());
        }
        band.threshold_db = map_number(map, "threshold_db", band.threshold_db)?;
        band.ratio = map_number(map, "ratio", band.ratio)?;
        if band.ratio < 1.0 {
            return Err("spectral_dynamic_eq ratio must be at least 1".into());
        }
        band.range_db = map_number(map, "range_db", band.range_db)?;
        band.attack_ms = map_number(map, "attack_ms", band.attack_ms)?;
        band.release_ms = map_number(map, "release_ms", band.release_ms)?;
        band.tilt_db_per_oct = map_number(map, "tilt_db_per_oct", band.tilt_db_per_oct)?;
        if let Some(ch) = map.get("channel") {
            if !ch.is_null() {
                band.channel = ch
                    .as_str()
                    .and_then(EqChannelTarget::parse)
                    .ok_or("Unknown spectral_dynamic_eq channel target")?;
            }
        }
        bands.push(band);
    }
    Ok(bands)
}

fn parse_speaker_layout(value: &Value, key: &str) -> Result<SpeakerLayout, String> {
    let raw = value
        .as_str()
        .ok_or_else(|| format!("Invalid {key}: expected speaker layout text"))?;
    SpeakerLayout::parse(raw).ok_or_else(|| format!("Unknown {key} {raw:?}"))
}

fn parse_spatial_object(value: &Value) -> Result<Option<SpatialObjectSettings>, String> {
    match value {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(SpatialObjectSettings::default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut obj = SpatialObjectSettings::default();
            obj.azimuth_deg = map_number(map, "azimuth_deg", obj.azimuth_deg)?;
            obj.elevation_deg = map_number(map, "elevation_deg", obj.elevation_deg)?;
            if !(-180.0..=180.0).contains(&obj.azimuth_deg) {
                return Err("spatial_object azimuth_deg must be between -180 and 180".into());
            }
            if !(-90.0..=90.0).contains(&obj.elevation_deg) {
                return Err("spatial_object elevation_deg must be between -90 and 90".into());
            }
            obj.distance = map_number(map, "distance", obj.distance)?;
            if !(0.05..=20.0).contains(&obj.distance) {
                return Err("spatial_object distance must be between 0.05 and 20".into());
            }
            obj.spread = map_number(map, "spread", obj.spread)?;
            if !(0.0..=1.0).contains(&obj.spread) {
                return Err("spatial_object spread must be between 0 and 1".into());
            }
            if let Some(lfe) = map.get("lfe_send_db") {
                obj.lfe_send_db = if lfe.is_null() {
                    f64::NEG_INFINITY
                } else {
                    lfe.as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or("Invalid spatial_object lfe_send_db")?
                };
            }
            obj.binaural = map_bool(map, "binaural", obj.binaural)?;
            Ok(Some(obj))
        }
        _ => Err("Invalid spatial_object".into()),
    }
}

fn parse_downmix(value: &Value) -> Result<Option<DownmixSettings>, String> {
    match value {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(DownmixSettings::default())),
        Value::Object(map) => {
            let mut dm = DownmixSettings::default();
            if let Some(m) = map.get("mode") {
                if !m.is_null() {
                    dm.mode = m
                        .as_str()
                        .and_then(DownmixMode::parse)
                        .ok_or("Unknown downmix mode")?;
                }
            }
            dm.center_mix_db = map_number(map, "center_mix_db", dm.center_mix_db)?;
            dm.surround_mix_db = map_number(map, "surround_mix_db", dm.surround_mix_db)?;
            dm.height_mix_db = map_number(map, "height_mix_db", dm.height_mix_db)?;
            if let Some(lfe) = map.get("lfe_policy") {
                if !lfe.is_null() {
                    dm.lfe_policy = lfe
                        .as_str()
                        .and_then(LfeDownmixPolicy::parse)
                        .ok_or("Unknown downmix lfe_policy")?;
                }
            }
            Ok(Some(dm))
        }
        _ => Err("Invalid downmix".into()),
    }
}

fn parse_plugins(value: &Value) -> Result<Vec<PluginSlotSettings>, String> {
    let entries = value.as_array().ok_or("plugins must be an array")?;
    let mut slots = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let map = entry
            .as_object()
            .ok_or_else(|| format!("plugins[{idx}] must be an object"))?;
        let id = match map.get("id") {
            Some(v) => v
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("plugins[{idx}].id must be non-empty text"))?
                .to_owned(),
            None => return Err(format!("plugins[{idx}] requires id")),
        };
        let path = match map.get("path") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("plugins[{idx}].path must be non-empty text"))?;
                if s.chars().any(char::is_control) {
                    return Err(format!("plugins[{idx}].path contains control characters"));
                }
                Some(s.to_owned())
            }
        };
        let bypass = map_bool(map, "bypass", false)?;
        let mix = map_number(map, "mix", 1.0)?;
        if !(0.0..=1.0).contains(&mix) {
            return Err(format!("plugins[{idx}].mix must be between 0 and 1"));
        }
        let mut params = std::collections::BTreeMap::new();
        if let Some(p) = map.get("params") {
            if !p.is_null() {
                let pmap = p
                    .as_object()
                    .ok_or_else(|| format!("plugins[{idx}].params must be an object"))?;
                for (k, v) in pmap {
                    let num = v
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| format!("plugins[{idx}].params.{k} must be a finite number"))?;
                    params.insert(k.clone(), num);
                }
            }
        }
        slots.push(PluginSlotSettings {
            id,
            path,
            bypass,
            mix,
            params,
        });
    }
    Ok(slots)
}

fn parse_transient_shaper(value: &Value) -> Result<Option<TransientShaperSettings>, String> {
    match value {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(TransientShaperSettings::default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut ts = TransientShaperSettings::default();
            ts.attack_db = map_number(map, "attack_db", ts.attack_db)?;
            ts.sustain_db = map_number(map, "sustain_db", ts.sustain_db)?;
            ts.attack_ms = map_number(map, "attack_ms", ts.attack_ms)?;
            ts.release_ms = map_number(map, "release_ms", ts.release_ms)?;
            Ok(Some(ts))
        }
        _ => Err("Invalid transient_shaper".into()),
    }
}

fn parse_multiband(value: &Value) -> Result<Option<MultibandSettings>, String> {
    match value {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(MultibandSettings::default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut mb = MultibandSettings::default();
            mb.low_crossover_hz = map_number(map, "low_crossover_hz", mb.low_crossover_hz)?;
            mb.high_crossover_hz = map_number(map, "high_crossover_hz", mb.high_crossover_hz)?;
            if mb.low_crossover_hz <= 0.0 || mb.high_crossover_hz <= mb.low_crossover_hz {
                return Err("multiband crossovers must satisfy 0 < low_crossover_hz < high_crossover_hz".into());
            }
            if let Some(low) = map.get("low") {
                if let Some(c) = merge_compressor(low, Some(mb.low))? {
                    mb.low = c;
                }
            }
            if let Some(mid) = map.get("mid") {
                if let Some(c) = merge_compressor(mid, Some(mb.mid))? {
                    mb.mid = c;
                }
            }
            if let Some(high) = map.get("high") {
                if let Some(c) = merge_compressor(high, Some(mb.high))? {
                    mb.high = c;
                }
            }
            Ok(Some(mb))
        }
        _ => Err("Invalid multiband".into()),
    }
}

fn parse_aux_fx(value: &Value) -> Result<Option<AuxFxSettings>, String> {
    match value {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(AuxFxSettings::default())),
        Value::Object(map) => {
            if !map_bool(map, "enabled", true)? {
                return Ok(None);
            }
            let mut fx = AuxFxSettings::default();
            if let Some(kind) = map.get("kind") {
                if !kind.is_null() {
                    fx.kind = kind
                        .as_str()
                        .and_then(AuxFxKind::parse)
                        .ok_or("Unknown aux_fx kind")?;
                }
            }
            fx.decay_seconds = map_number(map, "decay_seconds", fx.decay_seconds)?;
            fx.damping = map_number(map, "damping", fx.damping)?;
            fx.pre_delay_ms = map_number(map, "pre_delay_ms", fx.pre_delay_ms)?;
            fx.delay_ms = map_number(map, "delay_ms", fx.delay_ms)?;
            fx.right_delay_ms = map_number(map, "right_delay_ms", fx.right_delay_ms)?;
            fx.feedback = map_number(map, "feedback", fx.feedback)?;
            fx.wet = map_number(map, "wet", fx.wet)?;
            Ok(Some(fx))
        }
        _ => Err("Invalid aux_fx".into()),
    }
}

fn parse_vca_groups(x: &Value) -> Result<Vec<VcaGroupSettings>, String> {
    let Some(value) = x.get("vca_groups") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let entries = value.as_array().ok_or("vca_groups must be an array")?;
    let mut groups = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let map = entry
            .as_object()
            .ok_or_else(|| format!("VCA group {index} must be an object"))?;
        let name = match map.get("name") {
            None | Some(Value::Null) => format!("VCA {}", index + 1),
            Some(v) => v.as_str().ok_or("Invalid VCA group name")?.to_owned(),
        };
        let gain_db = map_number(map, "gain_db", 0.0)?;
        check_gain(x, gain_db)?;
        let mute = map_bool(map, "mute", false)?;
        groups.push(VcaGroupSettings { name, gain_db, mute });
    }
    Ok(groups)
}

fn parse_automation(value: &Value) -> Result<Vec<AutomationLane>, String> {
    let entries = value.as_array().ok_or("automation must be an array")?;
    let mut lanes = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = entry
            .as_object()
            .ok_or("automation lane must be an object")?;
        let target_str = map
            .get("target")
            .and_then(Value::as_str)
            .ok_or("automation lane requires target")?;
        let target = match target_str {
            "gain_db" | "gain" => AutomationTarget::GainDb,
            "pan" => AutomationTarget::Pan,
            "stereo_width" | "width" => AutomationTarget::StereoWidth,
            "send_level_db" | "send" => {
                let bus = map
                    .get("bus")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("send_level_db automation lane requires integer bus")?;
                AutomationTarget::SendLevelDb { bus }
            }
            "spatial_azimuth_deg" | "azimuth_deg" => AutomationTarget::SpatialAzimuthDeg,
            "spatial_elevation_deg" | "elevation_deg" => AutomationTarget::SpatialElevationDeg,
            "spatial_distance" | "distance" => AutomationTarget::SpatialDistance,
            _ => return Err(format!("Unknown automation target {target_str:?}")),
        };
        let curve = match map.get("curve") {
            None | Some(Value::Null) => AutomationCurve::Linear,
            Some(v) => v
                .as_str()
                .and_then(AutomationCurve::parse)
                .ok_or("Unknown automation curve")?,
        };
        let pts_val = map
            .get("points")
            .and_then(Value::as_array)
            .ok_or("automation lane requires points array")?;
        let mut points = Vec::with_capacity(pts_val.len());
        for pt in pts_val {
            let pmap = pt.as_object().ok_or("automation point must be an object")?;
            let time_seconds = map_number(pmap, "time_seconds", 0.0)?;
            if time_seconds < 0.0 {
                return Err("automation time_seconds must be non-negative".into());
            }
            let value = map_number(pmap, "value", 0.0)?;
            points.push(AutomationPoint { time_seconds, value });
        }
        points.sort_by(|a, b| a.time_seconds.total_cmp(&b.time_seconds));
        lanes.push(AutomationLane { target, curve, points });
    }
    Ok(lanes)
}

fn parse_buses(x: &Value, channels: usize) -> Result<Vec<BusSettings>, String> {
    let Some(value) = x.get("buses") else {
        return Ok(vec![BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            channels,
            gain_db: 0.0,
            mute: false,
            ..BusSettings::default()
        }]);
    };
    let entries = value.as_array().ok_or("buses must be an array")?;
    if entries.is_empty() {
        return Err("buses must name at least one bus".into());
    }
    let mut buses = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let map = entry
            .as_object()
            .ok_or_else(|| format!("Bus {index} must be an object"))?;
        let name = match map.get("name") {
            None | Some(Value::Null) => format!("Bus {}", index + 1),
            Some(value) => value.as_str().ok_or("Invalid bus name")?.to_owned(),
        };
        let destination = match map.get("destination").and_then(Value::as_str).unwrap_or("output") {
            "output" | "program" | "main" | "master" => Destination::Output,
            "monitor" | "cue" => Destination::Monitor,
            "submix" | "group" => Destination::Submix,
            "aux" | "fx" | "return" => Destination::Aux,
            _ => return Err("Unknown bus destination".into()),
        };
        let layout = match map.get("layout") {
            None | Some(Value::Null) => None,
            Some(v) => Some(parse_speaker_layout(v, "bus.layout")?),
        };
        let bus_channels = match map.get("channels") {
            None | Some(Value::Null) => layout.map(SpeakerLayout::channels).unwrap_or(channels),
            Some(value) => value
                .as_u64()
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| *count > 0)
                .ok_or("Invalid bus channels")?,
        };
        let input_trim_db = map_number(map, "input_trim_db", 0.0)?;
        let polarity_invert = map_bool(map, "polarity_invert", false)?;
        let stereo_width = map_number(map, "stereo_width", 1.0)?;
        if !(0.0..=2.0).contains(&stereo_width) {
            return Err("stereo_width must be between 0 and 2".into());
        }
        let mid_side = map_bool(map, "mid_side", false)?;
        let gain_db = map_number(map, "gain_db", 0.0)?;
        check_gain(x, gain_db)?;
        let mute = map_bool(map, "mute", false)?;
        let eq = match map.get("eq") {
            None | Some(Value::Null) => None,
            Some(eq_val) => {
                let mut settings = EqSettings::default();
                apply_eq_value(eq_val, &mut settings)?;
                Some(settings)
            }
        };
        let dynamic_eq = match map.get("dynamic_eq") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => parse_dynamic_eq(v)?,
        };
        let transient_shaper = match map.get("transient_shaper") {
            None | Some(Value::Null) => None,
            Some(v) => parse_transient_shaper(v)?,
        };
        let multiband = match map.get("multiband") {
            None | Some(Value::Null) => None,
            Some(v) => parse_multiband(v)?,
        };
        let compressor = match map.get("compressor") {
            None | Some(Value::Null) => None,
            Some(comp_val) => merge_compressor(comp_val, None)?,
        };
        let limiter = match map.get("limiter") {
            None | Some(Value::Null) => None,
            Some(lim_val) => merge_limiter(lim_val, None)?,
        };
        let aux_fx = match map.get("aux_fx") {
            None | Some(Value::Null) => None,
            Some(v) => parse_aux_fx(v)?,
        };
        let routes = match map.get("routes") {
            None | Some(Value::Null) => Vec::new(),
            Some(_) => parse_routes(entry, 0)?,
        };
        let automation = match map.get("automation") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => parse_automation(v)?,
        };
        let spectral_dynamic_eq = match map.get("spectral_dynamic_eq") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => parse_spectral_dynamic_eq(v)?,
        };
        let plugins = match map.get("plugins") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => parse_plugins(v)?,
        };
        let downmix = match map.get("downmix") {
            None | Some(Value::Null) => None,
            Some(v) => parse_downmix(v)?,
        };
        let ambisonics_rotation_deg = match map.get("ambisonics_rotation_deg") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let arr = v
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("ambisonics_rotation_deg must be a 3-element [yaw, pitch, roll] array")?;
                let mut rot = [0.0f64; 3];
                for (i, item) in arr.iter().enumerate() {
                    rot[i] = item
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or("ambisonics_rotation_deg elements must be finite numbers")?;
                }
                Some(rot)
            }
        };
        buses.push(BusSettings {
            name,
            destination,
            channels: bus_channels,
            layout,
            input_trim_db,
            polarity_invert,
            stereo_width,
            mid_side,
            gain_db,
            mute,
            eq,
            dynamic_eq,
            spectral_dynamic_eq,
            transient_shaper,
            multiband,
            compressor,
            limiter,
            aux_fx,
            plugins,
            downmix,
            ambisonics_rotation_deg,
            routes,
            automation,
        });
    }
    if !buses
        .iter()
        .any(|bus| bus.destination == Destination::Output)
    {
        return Err("Mixer requires an output bus".into());
    }
    Ok(buses)
}

fn parse_routes(
    spec: &Value,
    default_bus: usize,
) -> Result<Vec<Route>, String> {
    let Some(value) = spec.get("routes") else {
        let bus = match spec.get("bus") {
            None | Some(Value::Null) => default_bus,
            Some(value) => value
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .ok_or("Invalid bus")?,
        };
        let level_db = match spec.get("bus_level_db") {
            None | Some(Value::Null) => 0.0,
            Some(value) => value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or("Invalid bus_level_db")?,
        };
        return Ok(vec![Route::post_fader(bus, level_db)]);
    };
    if let Some(raw_text) = value.as_str() {
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return Ok(vec![Route::post_fader(default_bus, 0.0)]);
        }
        if trimmed.starts_with('[') {
            let parsed: Value = serde_json::from_str(trimmed).map_err(|_| "Invalid routes text")?;
            return parse_routes(&json!({"routes": parsed}), default_bus);
        }
        let mut routes = Vec::new();
        for token in trimmed.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
            let parts: Vec<&str> = token.split(':').map(str::trim).collect();
            let bus = parts
                .first()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or("Invalid route bus")?;
            let level_db = match parts.get(1).filter(|s| !s.is_empty()) {
                Some(s) => s
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or("Invalid route level_db")?,
                None => 0.0,
            };
            let tap = match parts.get(2).copied().unwrap_or("post_fader") {
                "" | "post_fader" => Tap::PostFader,
                "pre_fader" => Tap::PreFader,
                _ => return Err("Unknown route tap".into()),
            };
            routes.push(Route { bus, level_db, tap });
        }
        return Ok(routes);
    }
    let entries = value.as_array().ok_or("routes must be an array")?;
    let mut routes = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = entry.as_object().ok_or("Route must be an object")?;
        let bus = match map.get("bus") {
            None | Some(Value::Null) => default_bus,
            Some(value) => value
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .ok_or("Invalid route bus")?,
        };
        let level_db = map_number(map, "level_db", 0.0)?;
        let tap = match map.get("tap").and_then(Value::as_str).unwrap_or("post_fader") {
            "pre_fader" => Tap::PreFader,
            "post_fader" => Tap::PostFader,
            _ => return Err("Unknown route tap".into()),
        };
        routes.push(Route {
            bus,
            level_db,
            tap,
        });
    }
    Ok(routes)
}


fn flat_effect(spec: &Value, mapping: &[(&str, &str)], enabled_key: &str) -> Option<Value> {
    let mut object = serde_json::Map::new();
    let mut found = false;
    for (target, source) in mapping {
        if let Some(value) = spec.get(*source) {
            object.insert((*target).to_owned(), value.clone());
            found = true;
        }
    }
    if let Some(enabled) = spec.get(enabled_key) {
        object.insert("enabled".to_owned(), enabled.clone());
        found = true;
    }
    found.then_some(Value::Object(object))
}
struct ParsedTrack {
    settings: TrackSettings,
    preset_limiter: Option<LimiterSettings>,
}

fn parse_track(
    spec: &Value,
    channels: usize,
    default_bus: usize,
    limits: &Value,
) -> Result<ParsedTrack, String> {
    let mut eq = EqSettings::default();
    let mut gate = None;
    let mut compressor = None;
    let mut sidechain = None;
    let mut de_esser = None;
    let mut preset_limiter = None;
    if let Some(name) = spec.get("preset").and_then(Value::as_str) {
        let chain = crate::studio_audio_mixer::preset_chain(name)
            .ok_or_else(|| format!("Unknown preset chain {name:?}"))?;
        eq = chain.eq;
        gate = chain.gate;
        compressor = chain.compressor;
        de_esser = chain.de_esser;
        preset_limiter = chain.output_limiter;
    }
    apply_eq_fields(spec, &mut eq)?;
    if let Some(value) = spec.get("gate") {
        gate = merge_gate(value, gate)?;
    }
    if let Some(value) = spec.get("compressor") {
        compressor = merge_compressor(value, compressor)?;
        if let Some(sc) = compressor.as_ref().and_then(|c| c.sidechain) {
            sidechain = Some(sc);
        }
    }
    if let Some(value) = spec.get("sidechain") {
        let existing = sidechain.or_else(|| compressor.as_ref().and_then(|c| c.sidechain));
        sidechain = merge_sidechain(value, existing)?;
        if let Some(settings) = &mut compressor {
            settings.sidechain = None;
        }
    }
    if let Some(value) = spec.get("de_esser") {
        de_esser = merge_de_esser(value, de_esser)?;
    }
    if let Some(value) = flat_effect(
        spec,
        &[
            ("threshold_db", "gate_threshold_db"),
            ("hysteresis_db", "gate_hysteresis_db"),
            ("hold_ms", "gate_hold_ms"),
            ("attack_ms", "gate_attack_ms"),
            ("release_ms", "gate_release_ms"),
            ("range_db", "gate_range_db"),
            ("lookahead_ms", "gate_lookahead_ms"),
        ],
        "gate_enabled",
    ) {
        gate = merge_gate(&value, gate)?;
    }
    if let Some(value) = flat_effect(
        spec,
        &[
            ("threshold_db", "compressor_threshold_db"),
            ("ratio", "compressor_ratio"),
            ("knee_db", "compressor_knee_db"),
            ("attack_ms", "compressor_attack_ms"),
            ("release_ms", "compressor_release_ms"),
            ("makeup_db", "compressor_makeup_db"),
            ("rms_ms", "compressor_rms_ms"),
            ("mix", "compressor_mix"),
            ("auto_makeup", "compressor_auto_makeup"),
            ("sidechain_hpf_hz", "compressor_sidechain_hpf_hz"),
        ],
        "compressor_enabled",
    ) {
        compressor = merge_compressor(&value, compressor)?;
    }
    if let Some(value) = flat_effect(
        spec,
        &[
            ("source_track", "sidechain_source_track"),
            ("threshold_db", "sidechain_threshold_db"),
            ("ratio", "sidechain_ratio"),
            ("depth_db", "sidechain_depth_db"),
            ("attack_ms", "sidechain_attack_ms"),
            ("release_ms", "sidechain_release_ms"),
            ("key_hpf_hz", "sidechain_key_hpf_hz"),
        ],
        "sidechain_enabled",
    ) {
        let existing = sidechain.or_else(|| compressor.as_ref().and_then(|c| c.sidechain));
        sidechain = merge_sidechain(&value, existing)?;
        if let Some(settings) = &mut compressor {
            settings.sidechain = None;
        }
    }
    if let Some(value) = flat_effect(
        spec,
        &[
            ("frequency_hz", "de_esser_frequency_hz"),
            ("q", "de_esser_q"),
            ("threshold_db", "de_esser_threshold_db"),
            ("ratio", "de_esser_ratio"),
            ("attack_ms", "de_esser_attack_ms"),
            ("release_ms", "de_esser_release_ms"),
            ("max_reduction_db", "de_esser_max_reduction_db"),
            ("split_hz", "de_esser_split_hz"),
            ("listen", "de_esser_listen"),
            ("wideband", "de_esser_wideband"),
        ],
        "de_esser_enabled",
    ) {
        de_esser = merge_de_esser(&value, de_esser)?;
    }
    let dynamic_eq = match spec.get("dynamic_eq") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => parse_dynamic_eq(v)?,
    };
    let spectral_dynamic_eq = match spec.get("spectral_dynamic_eq") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => parse_spectral_dynamic_eq(v)?,
    };
    let plugins = match spec.get("plugins") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => parse_plugins(v)?,
    };
    let source_layout = match spec.get("source_layout") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_speaker_layout(v, "source_layout")?),
    };
    let spatial_object = match spec.get("spatial_object") {
        None | Some(Value::Null) => None,
        Some(v) => parse_spatial_object(v)?,
    };
    let transient_shaper = match spec.get("transient_shaper") {
        None | Some(Value::Null) => None,
        Some(v) => parse_transient_shaper(v)?,
    };
    let multiband = match spec.get("multiband") {
        None | Some(Value::Null) => None,
        Some(v) => parse_multiband(v)?,
    };
    let automation = match spec.get("automation") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => parse_automation(v)?,
    };
    let input_trim_db = number(spec, "input_trim_db", 0.0)?;
    let polarity_invert = optional_bool(spec, "polarity_invert", false)?;
    let stereo_width = number(spec, "stereo_width", 1.0)?;
    if !(0.0..=2.0).contains(&stereo_width) {
        return Err("stereo_width must be between 0 and 2".into());
    }
    let mid_side = optional_bool(spec, "mid_side", false)?;
    let vca_group = match spec.get("vca_group") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|idx| usize::try_from(idx).ok())
                .ok_or("Invalid vca_group")?,
        ),
    };
    let gain_db = number(spec, "gain_db", 0.0)?;
    check_gain(limits, gain_db)?;
    check_gain(spec, gain_db)?;
    let pan = number(spec, "pan", 0.0)?;
    if !(-1.0..=1.0).contains(&pan) {
        return Err("pan must be between -1 and 1".into());
    }
    let offset_seconds = number(spec, "offset_seconds", 0.0)?;
    if offset_seconds < 0.0 {
        return Err("offset_seconds must be nonnegative".into());
    }
    let sync_offset_ms = if let Some(value) = spec.get("sync_offset_ms") {
        value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or("Invalid sync_offset_ms")?
    } else if let Some(value) = spec.get("offset_ms") {
        value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or("Invalid offset_ms")?
    } else {
        offset_seconds * 1000.0
    };
    let name = spec
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| "Track".into());
    let settings = TrackSettings {
        name,
        channels,
        source_layout,
        input_trim_db,
        polarity_invert,
        stereo_width,
        mid_side,
        gain_db,
        pan,
        spatial_object,
        mute: spec["mute"].as_bool().unwrap_or(false),
        solo: spec["solo"].as_bool().unwrap_or(false),
        vca_group,
        routes: parse_routes(spec, default_bus)?,
        eq,
        dynamic_eq,
        spectral_dynamic_eq,
        gate,
        transient_shaper,
        multiband,
        compressor,
        sidechain,
        de_esser,
        plugins,
        sync_offset_ms,
        automation,
    };
    Ok(ParsedTrack {
        settings,
        preset_limiter,
    })
}

fn loudness_detail(reading: LoudnessReading) -> Value {
    json!({
        "integrated_lufs": reading.integrated_lufs,
        "momentary_lufs": reading.momentary_lufs,
        "short_term_lufs": reading.short_term_lufs,
    })
}

fn widget_loudness(output: &Soundtrack) -> Option<f64> {
    if output.frames() == 0 || output.channels == 0 {
        return None;
    }
    let mono: Vec<f64> = (0..output.frames())
        .map(|frame| {
            (0..output.channels)
                .map(|channel| f64::from(output.samples[frame * output.channels + channel]))
                .sum::<f64>()
                / output.channels as f64
        })
        .collect();
    crate::studio_mixer_widgets::gated_loudness_lufs(&mono, output.sample_rate)
}

fn audio_device_json(dev: &disc_os_ffi::audio_output::AudioOutputDevice) -> Value {
    json!({
        "id": dev.id,
        "name": dev.name,
        "default": dev.default,
        "channels": dev.channels,
        "sample_rate": dev.sample_rate,
        "backend": dev.backend,
    })
}

fn monitor_playback_json(rec: &disc_os_ffi::audio_output::MonitorPlaybackReceipt) -> Value {
    json!({
        "backend": rec.backend,
        "device_id": rec.device_id,
        "device_name": rec.device_name,
        "sample_rate": rec.sample_rate,
        "channels": rec.channels,
        "source_frames": rec.source_frames,
        "frames_written": rec.frames_written,
        "duration_ms": rec.duration_ms,
        "delivered_to_hardware": rec.delivered_to_hardware,
        "fallback_reason": rec.fallback_reason,
    })
}

fn compute_receipt_json(r: &crate::studio_audio_mixer::ComputeExecutionReceipt) -> Value {
    json!({
        "executed_device": r.executed_device,
        "executed_engine": r.executed_engine,
        "requested_backend": r.requested_backend,
        "memory_residency": r.memory_residency,
        "unified_memory": r.unified_memory,
        "system_memory_bytes": r.system_memory_bytes,
        "accelerator_dedicated_bytes": r.accelerator_dedicated_bytes,
        "accelerator_shared_bytes": r.accelerator_shared_bytes,
        "effective_memory_bytes": r.effective_memory_bytes,
        "bytes_processed": r.bytes_processed,
        "transfer_bytes": r.transfer_bytes,
        "execution_time_us": r.execution_time_us,
        "precision": r.precision,
        "cpu_arch": r.cpu_arch,
        "simd_backend": r.simd_backend,
        "vector_width_bits": r.vector_width_bits,
        "vector_extensions": r.vector_extensions,
        "matrix_extensions": r.matrix_extensions,
        "discovered_accelerators": r.discovered_accelerators.iter().map(|a| json!({
            "kind": a.kind,
            "name": a.name,
            "path": a.path,
            "vendor_id": a.vendor_id,
            "device_id": a.device_id,
            "dedicated_bytes": a.dedicated_bytes,
            "shared_bytes": a.shared_bytes,
            "unified_memory": a.unified_memory,
            "compute_capable": a.compute_capable,
            "ml_engine_count": a.ml_engine_count,
            "enabled": a.enabled,
        })).collect::<Vec<_>>(),
        "operation_receipts": r.operation_receipts.iter().map(|op| json!({
            "operation": op.operation,
            "executed_device": op.executed_device,
            "executed_engine": op.executed_engine,
            "precision": op.precision,
            "bytes_processed": op.bytes_processed,
            "transfer_bytes": op.transfer_bytes,
            "execution_time_us": op.execution_time_us,
        })).collect::<Vec<_>>(),
        "fallback_reason": r.fallback_reason,
    })
}

fn mixer_detail(
    report: &MixReport,
    output: &Soundtrack,
    topology: MixerTopology,
    widget: bool,
    resource_mode: &str,
    monitor_output_path: Option<&str>,
    monitor_playback: Option<&disc_os_ffi::audio_output::MonitorPlaybackReceipt>,
) -> Value {
    let base_loudness = if widget {
        widget_loudness(output)
    } else {
        report.output_loudness.integrated_lufs
    };
    let out_tp = crate::studio_audio_mixer::true_peak(&report.output);
    let mon_tp = crate::studio_audio_mixer::true_peak(&report.monitor);
    let bus_levels: Vec<Value> = report
        .bus_levels
        .iter()
        .map(|bus| {
            json!({
                "name": bus.name,
                "peak_db": bus.peak_db,
                "true_peak_db": bus.true_peak_db,
                "rms_db": bus.rms_db,
                "loudness": loudness_detail(bus.loudness),
                "loudness_lufs": bus.loudness.integrated_lufs,
                "loudness_range_lu": bus.loudness_range_lu,
                "stereo_correlation": bus.stereo_correlation,
                "compressor_reduction_db": bus.compressor_reduction_db,
                "limiter_reduction_db": bus.limiter_reduction_db,
            })
        })
        .collect();
    let track_reductions: Vec<Value> = report
        .track_reductions
        .iter()
        .map(|track| {
            json!({
                "name": track.name,
                "peak_db": track.peak_db,
                "rms_db": track.rms_db,
                "gate_reduction_db": track.gate_reduction_db,
                "compressor_reduction_db": track.compressor_reduction_db,
                "sidechain_reduction_db": track.sidechain_reduction_db,
                "de_esser_reduction_db": track.de_esser_reduction_db,
            })
        })
        .collect();
    let plugin_reports: Vec<Value> = report
        .plugin_reports
        .iter()
        .map(|p| {
            json!({
                "owner": p.owner,
                "id": p.id,
                "name": p.name,
                "abi": p.abi,
                "bypassed": p.bypassed,
                "latency_frames": p.latency_frames,
            })
        })
        .collect();
    let policy = json!({
        "resource_mode": resource_mode,
        "cores": topology.cores,
        "active_workers": report.active_workers,
        "worker_capacity": report.worker_capacity,
        "memory_ceiling_bytes": topology.memory_ceiling_bytes,
        "effective_memory_bytes": topology.effective_memory_bytes,
        "unified_memory": topology.unified_memory,
        "vector_width_bits": topology.vector_width_bits,
        "gpu_count": topology.gpu_count,
        "npu_count": topology.npu_count,
        "dsp_count": topology.dsp_count,
        "software_caps_lifted": topology.software_caps_lifted,
        "accelerators_uncapped": topology.accelerators_uncapped,
        "simd_backend": report.simd_backend,
    });
    let mut obj = json!({
        "true_peak": out_tp,
        "true_peak_db": 20.0 * out_tp.max(1e-12).log10(),
        "rms_db": report.output_rms_db,
        "loudness_lufs": base_loudness,
        "output_loudness": loudness_detail(report.output_loudness),
        "loudness_range_lu": report.output_loudness_range_lu,
        "stereo_correlation": report.output_stereo_correlation,
        "monitor_true_peak": mon_tp,
        "monitor_true_peak_db": 20.0 * mon_tp.max(1e-12).log10(),
        "monitor_rms_db": report.monitor_rms_db,
        "monitor_loudness": loudness_detail(report.monitor_loudness),
        "monitor_loudness_lufs": report.monitor_loudness.integrated_lufs,
        "monitor_loudness_range_lu": report.monitor_loudness_range_lu,
        "monitor_stereo_correlation": report.monitor_stereo_correlation,
        "monitor_gain_reduction_db": report.monitor_gain_reduction_db,
        "output_gain_reduction_db": report.output_gain_reduction_db,
    });
    obj["spatial_output_layout"] = json!(report.spatial_output_layout.map(SpeakerLayout::key));
    obj["spatial_monitor_layout"] = json!(report.spatial_monitor_layout.map(SpeakerLayout::key));
    obj["bus_levels"] = Value::Array(bus_levels);
    obj["track_reductions"] = Value::Array(track_reductions);
    obj["plugin_reports"] = Value::Array(plugin_reports);
    obj["pdc_latency_frames"] = json!(report.pdc_latency_frames);
    obj["simd_backend"] = json!(report.simd_backend);
    obj["workers"] = json!(report.active_workers);
    obj["active_workers"] = json!(report.active_workers);
    obj["worker_capacity"] = json!(report.worker_capacity);
    obj["track_workers_admitted"] = json!(report.track_workers_admitted);
    obj["bus_workers_admitted"] = json!(report.bus_workers_admitted);
    obj["limiter_workers_admitted"] = json!(report.limiter_workers_admitted);
    obj["compute_receipt"] = compute_receipt_json(&report.compute_receipt);
    obj["policy"] = policy;
    if let Some(mon_path) = monitor_output_path {
        obj["monitor_output"] = json!(mon_path);
    }
    if let Some(rec) = monitor_playback {
        obj["monitor_playback"] = monitor_playback_json(rec);
    }
    obj
}

fn parse_compute_policy(x: &Value) -> Result<ComputePolicy, String> {
    let mut policy = ComputePolicy::default();
    if let Some(v) = x.get("compute_backend") {
        if !v.is_null() {
            let raw = v
                .as_str()
                .ok_or("Invalid compute_backend: expected auto, cpu, gpu, npu, or dsp")?;
            policy.preferred_backend = ComputeBackendPreference::parse(raw)
                .ok_or_else(|| format!("Unknown compute_backend {raw:?}"))?;
        }
    }
    if x.get("disable_accelerators").and_then(Value::as_bool) == Some(true) {
        policy.disabled_accelerators.push("all".into());
    }
    if let Some(v) = x.get("disabled_accelerators") {
        if !v.is_null() {
            let arr = v
                .as_array()
                .ok_or("disabled_accelerators must be an array of device names or kinds")?;
            for item in arr {
                let s = item
                    .as_str()
                    .filter(|t| !t.trim().is_empty())
                    .ok_or("disabled_accelerators entries must be non-empty text")?;
                policy.disabled_accelerators.push(s.trim().to_owned());
            }
        }
    }
    Ok(policy)
}

fn parse_monitor_duration_ms(x: &Value) -> Result<u64, String> {
    match x.get("monitor_duration_ms") {
        None | Some(Value::Null) => Ok(250),
        Some(v) => {
            let ms = v
                .as_u64()
                .ok_or("Invalid monitor_duration_ms: expected positive integer milliseconds")?;
            if !(1..=10_000).contains(&ms) {
                return Err("Invalid monitor_duration_ms: must be between 1 and 10000 ms".into());
            }
            Ok(ms)
        }
    }
}

fn configured_studio_monitor_device() -> Option<String> {
    let path = crate::queue::home().join("studio.json");
    let raw = std::fs::read_to_string(path).ok()?;
    let doc: Value = serde_json::from_str(&raw).ok()?;
    doc.pointer("/user/audio.monitoring_device")
        .or_else(|| doc.get("audio.monitoring_device"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn mixer_widget_state_path() -> std::path::PathBuf {
    crate::queue::home().join("mixer_widget_state.json")
}

fn load_mixer_widget_state() -> Result<crate::studio_mixer_widgets::StudioAudioMixer, String> {
    let path = mixer_widget_state_path();
    if !path.is_file() {
        return Ok(crate::studio_mixer_widgets::StudioAudioMixer::new());
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Could not read mixer widget state: {e}"))?;
    crate::studio_mixer_widgets::StudioAudioMixer::from_state_json(&text)
}

fn save_mixer_widget_state(
    mixer: &crate::studio_mixer_widgets::StudioAudioMixer,
) -> Result<(), String> {
    let path = mixer_widget_state_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Could not create mixer widget state folder: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, mixer.to_state_json())
        .map_err(|e| format!("Could not write mixer widget state: {e}"))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("Could not commit mixer widget state: {e}"))?;
    Ok(())
}

fn format_widget_error(err: crate::studio_mixer_widgets::MixerError) -> String {
    use crate::studio_mixer_widgets::MixerError;
    match err {
        MixerError::UnknownTrack { index } => {
            format!("Mixer widget track {index} does not exist")
        }
        MixerError::FaderNotFinite { .. } => "Track fader level must be a finite number".into(),
        MixerError::SyncOffsetNotFinite { .. } => {
            "Track sync offset must be a finite number".into()
        }
        MixerError::SampleRateNotPositive { held } => {
            format!("Sample rate must be positive, found {held}")
        }
        MixerError::RequiresProfessionalMode { control } => {
            format!("Control {control:?} requires professional mode; switch mode to professional first")
        }
    }
}

fn mixer_widget_state_json(
    action: &str,
    mixer: &crate::studio_mixer_widgets::StudioAudioMixer,
    monitor_playback: Option<&disc_os_ffi::audio_output::MonitorPlaybackReceipt>,
    detail: Option<Value>,
) -> Value {
    let tracks: Vec<Value> = mixer
        .tracks()
        .iter()
        .enumerate()
        .map(|(index, t)| {
            json!({
                "index": index,
                "fader_db": t.fader_db,
                "muted": t.muted,
                "solo": t.solo,
                "sync_offset_ms": t.sync_offset_ms,
                "equalizer": t.equalizer,
                "noise_gate": t.noise_gate,
                "compressor": t.compressor,
                "sidechain": t.sidechain,
                "de_esser": t.de_esser,
                "limiter": t.limiter,
            })
        })
        .collect();
    let mut obj = json!({
        "action": action,
        "widget_id": crate::studio_mixer_widgets::AUDIO_MIXER_WIDGET_ID,
        "state": mixer.state().id(),
        "mode": mixer.mode().id(),
        "monitoring": mixer.is_monitoring(),
        "monitor_device": mixer.monitor_device(),
        "track_count": mixer.track_count(),
        "tracks": tracks,
        "loudness_lufs": mixer.loudness_lufs(),
        "declared_commands": crate::studio_mixer_widgets::StudioAudioMixer::declared_commands(),
    });
    if let Some(rec) = monitor_playback {
        obj["monitor_device"] = json!(rec.device_name);
        obj["monitor_device_id"] = json!(rec.device_id);
        obj["monitor_playback"] = monitor_playback_json(rec);
    }
    if let Some(d) = detail {
        obj["detail"] = d;
    }
    obj
}

fn apply_widget_control_mutations(
    mixer: &mut crate::studio_mixer_widgets::StudioAudioMixer,
    x: &Value,
    allow_dsp_objects: bool,
) -> Result<(), String> {
    use crate::studio_mixer_widgets::StudioMode;
    if let Some(mode_val) = x.get("mode") {
        if !mode_val.is_null() {
            let mode_str = mode_val
                .as_str()
                .ok_or("Invalid mode: expected basic or professional")?;
            let mode = StudioMode::from_id(mode_str)
                .ok_or_else(|| format!("Unknown mixer mode {mode_str:?}; expected basic or professional"))?;
            mixer.set_mode(mode);
        }
    }
    if x.get("add_track").and_then(Value::as_bool) == Some(true) {
        mixer.add_track();
    }
    if let Some(count_val) = x.get("add_tracks") {
        if !count_val.is_null() {
            let count = count_val
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= 64)
                .ok_or("Invalid add_tracks: expected integer between 0 and 64")?;
            for _ in 0..count {
                mixer.add_track();
            }
        }
    }
    if let Some(dev_val) = x.get("monitor_device") {
        if !dev_val.is_null() {
            let dev = dev_val
                .as_str()
                .ok_or("Invalid monitor_device: expected device name or Default")?;
            if disc_os_ffi::audio_output::is_disabled_device_name(dev) {
                mixer.stop_monitor();
                mixer.set_monitor_device(dev);
            } else if !disc_os_ffi::audio_output::is_default_device_name(dev) {
                let resolved = disc_os_ffi::audio_output::resolve_output_device(Some(dev))?;
                mixer.set_monitor_device(resolved.name);
            } else {
                mixer.set_monitor_device(crate::studio_mixer_widgets::MONITOR_DEVICE_DEFAULT);
            }
        }
    }
    let toggle_present = |key: &str| -> bool {
        match x.get(key) {
            None | Some(Value::Null) => false,
            Some(Value::Object(_)) if allow_dsp_objects => false,
            Some(_) => true,
        }
    };
    let has_track_mutation = [
        "fader_db",
        "muted",
        "equalizer",
        "noise_gate",
    ]
    .iter()
    .any(|k| x.get(*k).is_some_and(|v| !v.is_null()))
        || (!allow_dsp_objects
            && ["gain_db", "mute", "solo", "sync_offset_ms"]
                .iter()
                .any(|k| x.get(*k).is_some_and(|v| !v.is_null())))
        || ["compressor", "sidechain", "de_esser", "limiter"]
            .iter()
            .any(|k| toggle_present(k));
    if has_track_mutation {
        let track_index = match x.get("track_index") {
            None | Some(Value::Null) => 0usize,
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("Invalid track_index: expected non-negative integer")?,
        };
        if let Some(v) = x.get("fader_db").or_else(|| (!allow_dsp_objects).then(|| x.get("gain_db")).flatten()) {
            if !v.is_null() {
                let db = v.as_f64().ok_or("Invalid fader_db")?;
                mixer
                    .set_fader_db(track_index, db)
                    .map_err(format_widget_error)?;
            }
        }
        if let Some(v) = x.get("muted").or_else(|| (!allow_dsp_objects).then(|| x.get("mute")).flatten()) {
            if !v.is_null() {
                let flag = v.as_bool().ok_or("Invalid muted flag")?;
                mixer
                    .set_muted(track_index, flag)
                    .map_err(format_widget_error)?;
            }
        }
        if !allow_dsp_objects {
            if let Some(v) = x.get("solo") {
                if !v.is_null() {
                    let flag = v.as_bool().ok_or("Invalid solo flag")?;
                    mixer
                        .set_solo(track_index, flag)
                        .map_err(format_widget_error)?;
                }
            }
            if let Some(v) = x.get("sync_offset_ms") {
                if !v.is_null() {
                    let ms = v.as_f64().ok_or("Invalid sync_offset_ms")?;
                    mixer
                        .set_sync_offset_ms(track_index, ms)
                        .map_err(format_widget_error)?;
                }
            }
        }
        if let Some(v) = x.get("equalizer") {
            if !v.is_null() {
                let flag = v.as_bool().ok_or("Invalid equalizer flag")?;
                mixer
                    .set_equalizer(track_index, flag)
                    .map_err(format_widget_error)?;
            }
        }
        if let Some(v) = x.get("noise_gate") {
            if !v.is_null() {
                let flag = v.as_bool().ok_or("Invalid noise_gate flag")?;
                mixer
                    .set_noise_gate(track_index, flag)
                    .map_err(format_widget_error)?;
            }
        }
        if toggle_present("compressor") {
            let flag = x["compressor"].as_bool().ok_or("Invalid compressor flag")?;
            mixer
                .set_compressor(track_index, flag)
                .map_err(format_widget_error)?;
        }
        if toggle_present("sidechain") {
            let flag = x["sidechain"].as_bool().ok_or("Invalid sidechain flag")?;
            mixer
                .set_sidechain(track_index, flag)
                .map_err(format_widget_error)?;
        }
        if toggle_present("de_esser") {
            let flag = x["de_esser"].as_bool().ok_or("Invalid de_esser flag")?;
            mixer
                .set_de_esser(track_index, flag)
                .map_err(format_widget_error)?;
        }
        if toggle_present("limiter") {
            let flag = x["limiter"].as_bool().ok_or("Invalid limiter flag")?;
            mixer
                .set_limiter(track_index, flag)
                .map_err(format_widget_error)?;
        }
    }
    Ok(())
}

fn mixer_widget_action(action: &str, x: &Value) -> Result<Value, String> {
    match action {
        "list_monitor_devices" => {
            let devices = disc_os_ffi::audio_output::enumerate_output_devices();
            let default_dev = devices
                .iter()
                .find(|d| d.default)
                .or_else(|| devices.first())
                .map(audio_device_json);
            Ok(json!({
                "action": "list_monitor_devices",
                "widget_id": crate::studio_mixer_widgets::AUDIO_MIXER_WIDGET_ID,
                "device_count": devices.len(),
                "default_device": default_dev,
                "devices": devices.iter().map(audio_device_json).collect::<Vec<_>>(),
            }))
        }
        "list_plugins" => {
            let plugins = crate::studio_audio_mixer::builtin_plugins_json();
            Ok(json!({
                "action": "list_plugins",
                "widget_id": crate::studio_mixer_widgets::AUDIO_MIXER_WIDGET_ID,
                "plugin_count": plugins.len(),
                "plugins": plugins,
            }))
        }
        "state" | "status" => {
            let mixer = load_mixer_widget_state()?;
            let devices = disc_os_ffi::audio_output::enumerate_output_devices();
            let mut out = mixer_widget_state_json(action, &mixer, None, None);
            out["available_devices"] = json!(devices.iter().map(audio_device_json).collect::<Vec<_>>());
            Ok(out)
        }
        "configure" => {
            let mut mixer = load_mixer_widget_state()?;
            apply_widget_control_mutations(&mut mixer, x, false)?;
            save_mixer_widget_state(&mixer)?;
            Ok(mixer_widget_state_json("configure", &mixer, None, None))
        }
        "stop_monitor" => {
            let mut mixer = load_mixer_widget_state()?;
            mixer.stop_monitor();
            save_mixer_widget_state(&mixer)?;
            Ok(mixer_widget_state_json("stop_monitor", &mixer, None, None))
        }
        "reset_mixer_controls" => {
            let mut mixer = load_mixer_widget_state()?;
            mixer.reset();
            let studio_path = crate::queue::home().join("studio.json");
            if studio_path.is_file() {
                let mut reg = crate::engine_cli::runtime_settings().map_err(|e| {
                    format!("Failed to load runtime settings during mixer reset: {e}")
                })?;
                reg.set_user(
                    "audio.mixer_preset",
                    crate::settings_registry::SettingValue::Text("none".into()),
                )
                .map_err(|e| format!("Failed to reset audio.mixer_preset: {e}"))?;
                reg.set_user(
                    "audio.eq_enabled",
                    crate::settings_registry::SettingValue::Bool(false),
                )
                .map_err(|e| format!("Failed to reset audio.eq_enabled: {e}"))?;
                reg.set_user(
                    "audio.noise_gate_enabled",
                    crate::settings_registry::SettingValue::Bool(false),
                )
                .map_err(|e| format!("Failed to reset audio.noise_gate_enabled: {e}"))?;
                reg.set_user(
                    "audio.compressor_enabled",
                    crate::settings_registry::SettingValue::Bool(false),
                )
                .map_err(|e| format!("Failed to reset audio.compressor_enabled: {e}"))?;
                reg.set_user(
                    "audio.sidechain_enabled",
                    crate::settings_registry::SettingValue::Bool(false),
                )
                .map_err(|e| format!("Failed to reset audio.sidechain_enabled: {e}"))?;
                reg.set_user(
                    "audio.de_esser_enabled",
                    crate::settings_registry::SettingValue::Bool(false),
                )
                .map_err(|e| format!("Failed to reset audio.de_esser_enabled: {e}"))?;
                crate::engine_cli::save_runtime_settings(&reg).map_err(|e| {
                    format!("Failed to persist reset mixer controls to studio.json: {e}")
                })?;
            }
            save_mixer_widget_state(&mixer)?;
            let mut out = mixer_widget_state_json("reset_mixer_controls", &mixer, None, None);
            out["reset_controls"] = json!(true);
            Ok(out)
        }
        "monitor_mix" => {
            let mut mixer = load_mixer_widget_state()?;
            let has_audio_input = x.get("source").and_then(Value::as_str).is_some()
                || x.get("tracks")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty());
            apply_widget_control_mutations(&mut mixer, x, has_audio_input)?;
            let requested_device: Option<String> = x
                .get("monitor_device")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    let cur = mixer.monitor_device();
                    (!disc_os_ffi::audio_output::is_default_device_name(cur))
                        .then(|| cur.to_owned())
                })
                .or_else(configured_studio_monitor_device);
            if let Some(ref dev) = requested_device {
                if disc_os_ffi::audio_output::is_disabled_device_name(dev) {
                    return Err(
                        "Audio monitoring device is disabled; select an active monitoring output device"
                            .into(),
                    );
                }
            }
            let resolved =
                disc_os_ffi::audio_output::resolve_output_device(requested_device.as_deref())?;
            let duration_ms = parse_monitor_duration_ms(x)?;

            if has_audio_input {
                // Mix the provided source/tracks through the full DSP desk and
                // deliver the rendered monitor bus directly to the OS hardware device.
                let mut mix_inputs: Vec<(ParsedTrack, Soundtrack)> = Vec::new();
                let mut source_paths: Vec<String> = Vec::new();
                if let Some(tracks_arr) = x.get("tracks").and_then(Value::as_array) {
                    let rate_ref = {
                        let first_path = field(
                            tracks_arr.first().ok_or("tracks must not be empty")?,
                            "source",
                        )?;
                        let first_clip = media_source(first_path)?;
                        first_clip
                            .audio
                            .first()
                            .ok_or("Source has no audio")?
                            .sample_rate
                    };
                    let mut max_ch = 2usize;
                    let mut raw_tracks = Vec::new();
                    for spec in tracks_arr {
                        let path = field(spec, "source")?;
                        source_paths.push(path.to_owned());
                        let clip = media_source(path)?;
                        let sound = clip
                            .audio
                            .into_iter()
                            .next()
                            .ok_or("Source has no audio")?;
                        if sound.sample_rate != rate_ref {
                            return Err("Mixer tracks require matching sample rates".into());
                        }
                        max_ch = max_ch.max(sound.channels);
                        raw_tracks.push((spec, sound));
                    }
                    let buses = parse_buses(x, max_ch)?;
                    let default_bus = buses
                        .iter()
                        .position(|b| b.destination == Destination::Output)
                        .ok_or("Mixer requires an output bus")?;
                    for (spec, sound) in raw_tracks {
                        let parsed = parse_track(spec, sound.channels, default_bus, x)?;
                        mix_inputs.push((parsed, sound));
                    }
                } else {
                    let path = field(x, "source")?;
                    source_paths.push(path.to_owned());
                    let sound = source(x)?;
                    let buses = parse_buses(x, sound.channels)?;
                    let default_bus = buses
                        .iter()
                        .position(|b| b.destination == Destination::Output)
                        .ok_or("Mixer requires an output bus")?;
                    let parsed = parse_track(x, sound.channels, default_bus, x)?;
                    mix_inputs.push((parsed, sound));
                }
                while mixer.track_count() < mix_inputs.len() {
                    mixer.add_track();
                }
                let rate = mix_inputs[0].1.sample_rate;
                let bus_ch = mix_inputs
                    .iter()
                    .map(|(_, s)| s.channels)
                    .max()
                    .unwrap_or(2);
                let src_refs: Vec<&str> = source_paths.iter().map(String::as_str).collect();
                // Strip monitor_device/monitor_to_device inside run_mixer_group so
                // hardware playback runs exactly once here with the resolved endpoint.
                let mut inner_x = x.clone();
                if let Some(map) = inner_x.as_object_mut() {
                    map.remove("monitor_device");
                    map.remove("monitor_to_device");
                }
                let (report, output, pending_monitor, mut detail) =
                    run_mixer_group(rate, bus_ch, mix_inputs, &inner_x, true, &src_refs)?;
                let mon_block = if report.monitor.frames() > 0 && report.monitor.channels() > 0 {
                    &report.monitor
                } else {
                    &report.output
                };
                let playback = disc_os_ffi::audio_output::play_monitor_pcm(
                    Some(&resolved.id),
                    rate,
                    mon_block.channels().clamp(1, u16::MAX as usize) as u16,
                    mon_block.samples(),
                    Some(duration_ms),
                )?;
                let mono: Vec<f64> = (0..output.frames())
                    .map(|frame| {
                        (0..output.channels)
                            .map(|ch| f64::from(output.samples[frame * output.channels + ch]))
                            .sum::<f64>()
                            / output.channels.max(1) as f64
                    })
                    .collect();
                let _ = mixer
                    .measure_loudness(&mono, output.sample_rate)
                    .map_err(format_widget_error)?;
                mixer.set_monitor_device(resolved.name.clone());
                mixer.monitor_mix();
                save_mixer_widget_state(&mixer)?;
                detail["monitor_playback"] = monitor_playback_json(&playback);
                let mut response =
                    mixer_widget_state_json("monitor_mix", &mixer, Some(&playback), Some(detail));
                if x.get("output").and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
                    let saved = save(x, &output, response["detail"].clone())?;
                    response["output"] = saved["output"].clone();
                    response["frames"] = saved["frames"].clone();
                    response["channels"] = saved["channels"].clone();
                    response["sample_rate"] = saved["sample_rate"].clone();
                }
                if let Some((mon_path, mon_sound)) = pending_monitor {
                    write_wave(&mon_path, &mon_sound, WaveFormat::Float32)
                        .map_err(|e| e.to_string())?;
                    response["monitor_output"] = json!(mon_path.display().to_string());
                }
                Ok(response)
            } else {
                // Live widget monitor arming: open and verify real hardware endpoint
                // with a bounded silent calibration buffer (never fabricating loudness).
                let probe_rate = resolved.sample_rate.max(48_000);
                let probe_ch = resolved.channels.clamp(1, 2);
                let probe_ms = duration_ms.min(40);
                let probe_frames = ((probe_rate as u64 * probe_ms) / 1000).max(64) as usize;
                let silence = vec![0.0f32; probe_frames * probe_ch as usize];
                let playback = disc_os_ffi::audio_output::play_monitor_pcm(
                    Some(&resolved.id),
                    probe_rate,
                    probe_ch,
                    &silence,
                    Some(probe_ms),
                )?;
                mixer.set_monitor_device(resolved.name.clone());
                mixer.monitor_mix();
                save_mixer_widget_state(&mixer)?;
                Ok(mixer_widget_state_json(
                    "monitor_mix",
                    &mixer,
                    Some(&playback),
                    None,
                ))
            }
        }
        other => Err(format!(
            "Unknown mixer action {other:?}; expected mix, monitor_mix, stop_monitor, reset_mixer_controls, configure, state, list_monitor_devices, or list_plugins"
        )),
    }
}

fn run_mixer_group(
    rate: u32,
    bus_channels: usize,
    inputs: Vec<(ParsedTrack, Soundtrack)>,
    x: &Value,
    widget: bool,
    source_paths: &[&str],
) -> Result<(MixReport, Soundtrack, Option<(std::path::PathBuf, Soundtrack)>, Value), String> {
    let buses = parse_buses(x, bus_channels)?;
    let vca_groups = parse_vca_groups(x)?;
    let mut mixer = Mixer::new(rate);
    let compute_policy = parse_compute_policy(x)?;
    mixer.set_compute_policy(compute_policy);
    let mut resource_mode = crate::memory_budget::shared_policy().mode;
    if let Some(mode) = x.get("resource_mode").or_else(|| x.get("resource_policy")) {
        if !mode.is_null() {
            let text = mode.as_str().ok_or("Invalid resource_mode")?;
            let parsed = crate::memory_budget::ResourceMode::parse_strict(text)
                .ok_or_else(|| format!("Unknown resource mode {text:?}"))?;
            mixer.set_resource_mode(parsed);
            resource_mode = parsed;
        }
    }
    if x.get("yolo").and_then(Value::as_bool) == Some(true) {
        mixer.set_resource_mode(crate::memory_budget::ResourceMode::Yolo);
        resource_mode = crate::memory_budget::ResourceMode::Yolo;
    }
    for bus in buses {
        mixer.add_bus(bus).map_err(|e| e.to_string())?;
    }
    for vca in vca_groups {
        mixer.add_vca_group(vca);
    }
    let top_preset_limiter = x
        .get("preset")
        .and_then(Value::as_str)
        .and_then(crate::studio_audio_mixer::preset_chain)
        .and_then(|c| c.output_limiter);
    let preset_limiter = inputs
        .iter()
        .find_map(|(parsed, _)| parsed.preset_limiter)
        .or(top_preset_limiter);
    let mut output_limiter = preset_limiter;
    if let Some(value) = x.get("limiter") {
        output_limiter = merge_limiter(value, output_limiter)?;
    }
    if let Some(value) = x.get("output_limiter") {
        output_limiter = merge_limiter(value, output_limiter)?;
    }
    if let Some(value) = flat_effect(
        x,
        &[
            ("ceiling_db", "limiter_ceiling_db"),
            ("lookahead_ms", "limiter_lookahead_ms"),
            ("attack_ms", "limiter_attack_ms"),
            ("release_ms", "limiter_release_ms"),
        ],
        "limiter_enabled",
    ) {
        output_limiter = merge_limiter(&value, output_limiter)?;
    }
    let mut monitor_limiter = match x.get("monitor_limiter") {
        None | Some(Value::Null) => None,
        Some(value) => merge_limiter(value, None)?,
    };
    if let Some(value) = flat_effect(
        x,
        &[
            ("ceiling_db", "monitor_limiter_ceiling_db"),
            ("lookahead_ms", "monitor_limiter_lookahead_ms"),
            ("attack_ms", "monitor_limiter_attack_ms"),
            ("release_ms", "monitor_limiter_release_ms"),
        ],
        "monitor_limiter_enabled",
    ) {
        monitor_limiter = merge_limiter(&value, monitor_limiter)?;
    }
    mixer.set_output_limiter(output_limiter);
    mixer.set_monitor_limiter(monitor_limiter);

    let mut parsed_inputs = Vec::with_capacity(inputs.len());
    let mut frames = 0usize;
    for (mut parsed, sound) in inputs {
        let track_channels = sound.channels;
        parsed.settings.channels = track_channels;
        let shift = parsed.settings.sync_offset_ms * 0.001 * rate as f64;
        if !shift.is_finite() {
            return Err("Invalid sync offset".into());
        }
        let length = ((sound.frames() as f64) + shift).round();
        if length < 0.0 || !length.is_finite() {
            return Err("Mix duration overflow".into());
        }
        frames = frames.max(length as usize);
        parsed_inputs.push((parsed.settings, sound));
    }
    if frames == 0 {
        return Err("Mixer output would be empty".into());
    }
    let mut blocks = Vec::with_capacity(parsed_inputs.len());
    for (mut settings, sound) in parsed_inputs {
        let track_channels = sound.channels;
        let offset_ms = settings.sync_offset_ms;
        settings.sync_offset_ms = 0.0;
        let mut samples = output_samples(frames, track_channels)?;
        if offset_ms == 0.0 {
            let copy_frames = sound.frames().min(frames);
            let copy_len = copy_frames * track_channels;
            samples[..copy_len].copy_from_slice(&sound.samples[..copy_len]);
        } else {
            let buffer_frames = sound.frames().max(frames);
            let mut channels_buf = vec![vec![0.0; buffer_frames]; track_channels];
            for frame in 0..sound.frames() {
                for channel in 0..track_channels {
                    channels_buf[channel][frame] =
                        f64::from(sound.samples[frame * track_channels + channel]);
                }
            }
            crate::studio_audio_mixer::apply_sync_offset(&mut channels_buf, offset_ms, rate);
            for frame in 0..frames {
                for channel in 0..track_channels {
                    samples[frame * track_channels + channel] = channels_buf[channel][frame] as f32;
                }
            }
        }
        mixer.add_track(settings).map_err(|e| e.to_string())?;
        blocks.push(Block::new(track_channels, samples).map_err(|e| e.to_string())?);
    }
    let report = mixer.mix(&blocks).map_err(|e| e.to_string())?;
    let output_channels = report.output.channels();
    if output_channels == 0 {
        return Err("Mixer produced no output bus".into());
    }
    // Validate monitor_output without writing yet so any later output validation
    // error cannot leave an orphan monitor WAV behind on disk.
    let (monitor_output_path, pending_monitor) =
        if let Some(mon_path) = x.get("monitor_output").and_then(Value::as_str) {
            if mon_path.is_empty() {
                (None, None)
            } else {
                if !mon_path.to_ascii_lowercase().ends_with(".wav") {
                    return Err("monitor_output requires a WAV path".into());
                }
                if report.monitor.channels() == 0 || report.monitor.frames() == 0 {
                    return Err("monitor_output requires a monitor bus".into());
                }
                refuse_parent_dir_segments(mon_path, "monitor_output")?;
                let dest = Path::new(mon_path);
                let out_str = x.get("output").and_then(Value::as_str);
                let mut disallowed: Vec<&str> = source_paths.to_vec();
                if let Some(out) = out_str {
                    disallowed.push(out);
                }
                if dest.exists()
                    || dest.symlink_metadata().is_ok()
                    || disallowed.iter().any(|s| {
                        *s == mon_path
                            || normalize_collision_path(Path::new(s))
                                == normalize_collision_path(dest)
                    })
                {
                    return Err("monitor_output must be a new path, distinct from output".into());
                }
                let mon_sound = Soundtrack::new(
                    rate,
                    report.monitor.channels(),
                    report.monitor.samples().to_vec(),
                );
                (Some(mon_path), Some((dest.to_path_buf(), mon_sound)))
            }
        } else {
            (None, None)
        };
    let output = Soundtrack::new(rate, output_channels, report.output.samples().to_vec());
    let monitor_playback = {
        let want_device = x.get("monitor_to_device").and_then(Value::as_bool) == Some(true)
            || x.get("monitor_device")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
        if want_device {
            let requested = x
                .get("monitor_device")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let duration_ms = parse_monitor_duration_ms(x)?;
            let mon_block = if report.monitor.frames() > 0 && report.monitor.channels() > 0 {
                &report.monitor
            } else {
                &report.output
            };
            let rec = disc_os_ffi::audio_output::play_monitor_pcm(
                requested,
                rate,
                mon_block.channels().clamp(1, u16::MAX as usize) as u16,
                mon_block.samples(),
                Some(duration_ms),
            )?;
            Some(rec)
        } else {
            None
        }
    };
    let detail = mixer_detail(
        &report,
        &output,
        mixer.topology(),
        widget,
        resource_mode.key(),
        monitor_output_path,
        monitor_playback.as_ref(),
    );
    Ok((report, output, pending_monitor, detail))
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
/// Execute a file-backed audio workflow across any supported audio or media
/// container format; transitions and synchronization also take `second`.
pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    // The loudness, mastering and routing workflows carry their own sources
    // and outputs; they never enter the media-operation gate.
    match name {
        "audio_loudness" => return audio_loudness_operation(x),
        "audio_mastering" => return audio_mastering_operation(x),
        "audio_route" => return audio_route_operation(x),
        _ => {}
    }
    if matches!(name, "studio_audio_mixer" | "mixer_widgets") {
        if let Some(action_val) = x.get("action") {
            if !action_val.is_null() {
                let action = action_val
                    .as_str()
                    .ok_or("Invalid mixer action: expected text")?;
                if action != "mix" {
                    return mixer_widget_action(action, x);
                }
            }
        }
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
            ![
                ".wav", ".wave", ".aac", ".ac3", ".mp2", ".mp3", ".m4a", ".m4b", ".flac", ".alac",
                ".aif", ".aiff", ".aifc", ".ogg", ".oga", ".opus", ".mka",
            ]
            .iter()
            .any(|suffix| lower.ends_with(suffix))
        }))
    {
        return media_operation(name, x);
    }
    let input = source(x)?;
    match name {
        "studio_audio_mixer" | "mixer_widgets" => {
            let rate = input.sample_rate;
            let channels = input.channels;
            let buses = parse_buses(x, channels)?;
            let default_bus = buses
                .iter()
                .position(|bus| bus.destination == Destination::Output)
                .ok_or("Mixer requires an output bus")?;
            let parsed = parse_track(x, channels, default_bus, x)?;
            let src_refs: Vec<&str> = x
                .get("source")
                .and_then(Value::as_str)
                .into_iter()
                .collect();
            let (_report, output, pending_monitor, detail) = run_mixer_group(
                rate,
                channels,
                vec![(parsed, input)],
                x,
                name == "mixer_widgets",
                &src_refs,
            )?;
            let saved = save(x, &output, detail)?;
            if let Some((mon_path, mon_sound)) = pending_monitor {
                if let Err(err) = write_wave(&mon_path, &mon_sound, WaveFormat::Float32) {
                    if let Some(out_path) = saved["output"].as_str() {
                        let _ = std::fs::remove_file(out_path);
                    }
                    return Err(err.to_string());
                }
            }
            Ok(saved)
        }
        "audio_restoration" => {
            let output_path = field(x, "output")?;
            let format_opt = x.get("format").and_then(Value::as_str);
            if AudioFormat::resolve_output(Path::new(output_path), format_opt)?.supports_video() {
                return Err(
                    "Video container output for audio_restoration requires a video source".into(),
                );
            }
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

/// EBU R128 loudness measurement and normalisation across all audio tracks of
/// one audio or media file, preserving video streams when writing a video
/// container and ordering English first and default.
fn audio_loudness_operation(x: &Value) -> Result<Value, String> {
    let source_path = field(x, "source")?;
    refuse_parent_dir_segments(source_path, "source")?;
    let output_path = field(x, "output")?;
    validate_new_output_path(output_path, &[source_path])?;
    let format_opt = optional_str(x, "format")?;
    let out_fmt = AudioFormat::resolve_output(Path::new(output_path), format_opt)?;
    let bitrate_opt = bitrate_from_input(x)?;
    if let Some(br) = bitrate_opt {
        out_fmt.validate_bitrate_kbps(br, None, true)?;
    }
    let track_opt = optional_usize(x, "track", "audio_loudness")?;
    let downmix = optional_bool(x, "downmix", false)?;
    if track_opt.is_some() && downmix {
        return Err("Cannot combine explicit track selection (`track`) with `downmix`".into());
    }

    let target_lufs = sound_level(x, "target_lufs", -23.0)?;
    let ceiling_db = sound_level(x, "ceiling_db", -1.0)?;
    let dialogue = optional_bool(x, "dialogue", true)?;
    let limit = optional_bool(x, "limit", true)?;
    let (attack_ms, release_ms, lookahead_ms) = parse_limiter_timings(x)?;

    let program = read_media(Path::new(source_path))?;
    let selected_tracks =
        resolve_operation_tracks(program.audio, track_opt, downmix, out_fmt)?;
    if let Some(br) = bitrate_opt {
        for tr in &selected_tracks {
            out_fmt.validate_bitrate_kbps(br, Some(tr.channels), true)?;
        }
    }

    let topology = active_topology(false);
    let (results, _receipt) = parallel_map(
        &topology,
        "audio_loudness",
        &selected_tracks,
        |input| -> Result<(Soundtrack, Value, Option<f64>, Option<f64>, f64, f64, f64), String> {
            let samples: Vec<f64> = input.samples.iter().copied().map(f64::from).collect();
            let before =
                crate::planner::measure_soundtrack(&samples, input.channels, input.sample_rate)
                    .map_err(|e| e.to_string())?;
            let gain_db = match before.integrated {
                Some(loudness) => target_lufs - loudness,
                None => 0.0,
            };
            let (worked, total_gain_db) = if dialogue {
                let mut compression = crate::planner::CompressionSettings::legacy_dialogue();
                compression.makeup_db = gain_db;
                let compressed = crate::planner::compress(
                    &samples,
                    input.channels,
                    input.sample_rate,
                    &compression,
                )
                .map_err(|e| e.to_string())?;
                // The compressor's make-up gain was measured against the
                // uncompressed programme, and dynamic material loses crest
                // factor to the compressor; re-measure and apply the residual
                // so the output lands on the target instead of a few LU below.
                let residual_db = match crate::planner::measure_soundtrack(
                    &compressed,
                    input.channels,
                    input.sample_rate,
                )
                .map_err(|e| e.to_string())?
                .integrated
                {
                    Some(loudness) => target_lufs - loudness,
                    None => 0.0,
                };
                let residual = 10f64.powf(residual_db / 20.0);
                (
                    compressed
                        .iter()
                        .map(|&value| value * residual)
                        .collect::<Vec<f64>>(),
                    gain_db + residual_db,
                )
            } else {
                let linear = 10f64.powf(gain_db / 20.0);
                (
                    samples.iter().map(|&value| value * linear).collect::<Vec<f64>>(),
                    gain_db,
                )
            };
            let worked = if limit {
                let limiter = crate::planner::LimiterSettings {
                    attack_ms,
                    release_ms,
                    lookahead_ms,
                };
                crate::planner::limit_to_ceiling(
                    &worked,
                    input.channels,
                    input.sample_rate,
                    ceiling_db,
                    &limiter,
                )
                .map_err(|e| e.to_string())?
            } else {
                worked
            };
            let after =
                crate::planner::measure_soundtrack(&worked, input.channels, input.sample_rate)
                    .map_err(|e| e.to_string())?;
            if limit && after.true_peak.is_finite() && after.true_peak > ceiling_db + 1e-6 {
                return Err(format!(
                    "True-peak ceiling {ceiling_db:.2} dBTP was exceeded ({:.2} dBTP)",
                    after.true_peak
                ));
            }
            let mut out = Soundtrack::new(
                input.sample_rate,
                input.channels,
                worked.iter().map(|&value| value as f32).collect(),
            );
            out.language = input.language;
            out.name = input.name.clone();
            let lang_str = std::str::from_utf8(&out.language).unwrap_or("und");
            let meta = json!({
                "language": lang_str,
                "name": out.name,
                "channels": out.channels,
                "sample_rate": out.sample_rate,
                "frames": out.frames(),
                "measured_lufs": before.integrated,
                "output_lufs": after.integrated,
                "applied_gain_db": total_gain_db,
                "true_peak_before_dbtp": before.true_peak,
                "true_peak_after_dbtp": after.true_peak,
            });
            Ok((
                out,
                meta,
                before.integrated,
                after.integrated,
                total_gain_db,
                before.true_peak,
                after.true_peak,
            ))
        },
    );

    let mut processed = Vec::with_capacity(results.len());
    let mut track_reports = Vec::with_capacity(results.len());
    let mut primary_stats = None;
    for (idx, res) in results.into_iter().enumerate() {
        let (tr, mut meta, before_lufs, after_lufs, gain_db, tp_before, tp_after) = res?;
        meta["default"] = Value::Bool(idx == 0);
        if idx == 0 {
            primary_stats = Some((before_lufs, after_lufs, gain_db, tp_before, tp_after));
        }
        processed.push(tr);
        track_reports.push(meta);
    }
    let (before_lufs, after_lufs, gain_db, tp_before, tp_after) =
        primary_stats.ok_or("Source has no audio")?;
    let out_program = MediaProgram {
        video_compressed: program.video_compressed,
        video_decoded: program.video_decoded,
        audio: processed,
    };
    save_program(
        x,
        &out_program,
        &[],
        json!({
            "target_lufs": target_lufs,
            "measured_lufs": before_lufs,
            "output_lufs": after_lufs,
            "applied_gain_db": gain_db,
            "true_peak_before_dbtp": tp_before,
            "true_peak_after_dbtp": tp_after,
            "dialogue": dialogue,
            "limited": limit,
            "tracks": track_reports,
        }),
    )
}

/// The full mastering chain across every audio track of one audio or media
/// file: speech clean-up equalisation, arrangement folding with low-frequency
/// routing, loudness normalisation and true-peak limiting.
fn audio_mastering_operation(x: &Value) -> Result<Value, String> {
    use crate::audio_mastering::{
        DownmixTarget, LowFrequencyRouting, MasteringRequest, SpeechCleanup,
    };
    let source_path = field(x, "source")?;
    refuse_parent_dir_segments(source_path, "source")?;
    let output_path = field(x, "output")?;
    validate_new_output_path(output_path, &[source_path])?;
    let format_opt = optional_str(x, "format")?;
    let out_fmt = AudioFormat::resolve_output(Path::new(output_path), format_opt)?;
    let bitrate_opt = bitrate_from_input(x)?;
    if let Some(br) = bitrate_opt {
        out_fmt.validate_bitrate_kbps(br, None, true)?;
    }
    let track_opt = optional_usize(x, "track", "audio_mastering")?;
    let downmix = optional_bool(x, "downmix", false)?;
    if track_opt.is_some() && downmix {
        return Err("Cannot combine explicit track selection (`track`) with `downmix`".into());
    }

    let target_lufs = sound_level(x, "target_lufs", -16.0)?;
    let ceiling_db = sound_level(x, "ceiling_db", -1.0)?;
    let limit = optional_bool(x, "limit", true)?;
    let arrangement = optional_str(x, "arrangement")?.unwrap_or("source");
    let low_frequency = optional_str(x, "low_frequency")?.unwrap_or("drop");
    let cleanup = optional_bool(x, "cleanup", true)?;
    let target = match arrangement {
        "source" => DownmixTarget::Source,
        "mono" => DownmixTarget::Mono,
        "stereo" => DownmixTarget::Stereo,
        "surround_five" => DownmixTarget::SurroundFive,
        "surround_seven" => DownmixTarget::SurroundSeven,
        other => return Err(format!("Unknown arrangement {other}")),
    };
    let routing = match low_frequency {
        "drop" => LowFrequencyRouting::Drop,
        "to_surround" => LowFrequencyRouting::ToSurround,
        "to_front" => LowFrequencyRouting::ToFront,
        other => return Err(format!("Unknown low_frequency {other}")),
    };
    let parsed_cleanup = parse_mastering_cleanup(x)?;
    let cleanup_settings = if cleanup {
        parsed_cleanup
    } else {
        SpeechCleanup::default()
    };
    let program = read_media(Path::new(source_path))?;
    let selected_tracks =
        resolve_operation_tracks(program.audio, track_opt, downmix, out_fmt)?;
    if cleanup {
        for tr in &selected_tracks {
            let nyquist = f64::from(tr.sample_rate) * 0.5;
            if cleanup_settings.rumble_cutoff >= nyquist
                || cleanup_settings.hum_frequency >= nyquist
                || cleanup_settings.presence_frequency >= nyquist
            {
                return Err(format!(
                    "Mastering cleanup filter frequency must be below the track Nyquist frequency ({nyquist:.1} Hz)"
                ));
            }
        }
    }
    if let Some(br) = bitrate_opt {
        for tr in &selected_tracks {
            let out_ch = match target {
                DownmixTarget::Source => tr.channels,
                DownmixTarget::Mono => 1,
                DownmixTarget::Stereo => 2,
                DownmixTarget::SurroundFive => 6,
                DownmixTarget::SurroundSeven => 8,
            };
            out_fmt.validate_bitrate_kbps(br, Some(out_ch), true)?;
        }
    }
    let request = MasteringRequest {
        target_loudness: target_lufs,
        peak_ceiling: ceiling_db,
        limit,
        cleanup: cleanup_settings,
        target,
        low_frequency: routing,
    };

    let topology = active_topology(false);
    let (results, _receipt) = parallel_map(
        &topology,
        "audio_mastering",
        &selected_tracks,
        |input| -> Result<(Soundtrack, crate::audio_mastering::MasteringReport), String> {
            let (mut mastered, report) =
                crate::audio_mastering::master(input, &request).map_err(|e| e.to_string())?;
            if limit
                && report.after.max_true_peak.is_finite()
                && report.after.max_true_peak > ceiling_db + 1e-6
            {
                return Err(format!(
                    "True-peak ceiling {ceiling_db:.2} dBTP was exceeded ({:.2} dBTP)",
                    report.after.max_true_peak
                ));
            }
            mastered.language = input.language;
            mastered.name = input.name.clone();
            Ok((mastered, report))
        },
    );

    let mut processed = Vec::with_capacity(results.len());
    let mut track_reports = Vec::with_capacity(results.len());
    let mut primary_report = None;
    for (idx, res) in results.into_iter().enumerate() {
        let (tr, report) = res?;
        let lang_str = std::str::from_utf8(&tr.language).unwrap_or("und");
        track_reports.push(json!({
            "language": lang_str,
            "name": tr.name,
            "default": idx == 0,
            "channels": tr.channels,
            "sample_rate": tr.sample_rate,
            "frames": tr.frames(),
            "measured_lufs": report.before.integrated,
            "output_lufs": report.after.integrated,
            "applied_gain_db": report.gain,
            "true_peak_before_dbtp": report.before.max_true_peak,
            "true_peak_after_dbtp": report.after.max_true_peak,
            "limited": report.limited,
        }));
        if idx == 0 {
            primary_report = Some(report);
        }
        processed.push(tr);
    }
    let report = primary_report.ok_or("Source has no audio")?;
    let out_program = MediaProgram {
        video_compressed: program.video_compressed,
        video_decoded: program.video_decoded,
        audio: processed,
    };
    save_program(
        x,
        &out_program,
        &[],
        json!({
            "target_lufs": target_lufs,
            "measured_lufs": report.before.integrated,
            "output_lufs": report.after.integrated,
            "applied_gain_db": report.gain,
            "true_peak_before_dbtp": report.before.max_true_peak,
            "true_peak_after_dbtp": report.after.max_true_peak,
            "limited": report.limited,
            "arrangement": arrangement,
            "low_frequency": low_frequency,
            "cleanup": cleanup,
            "tracks": track_reports,
        }),
    )
}

/// Multi-bus routing: every source file is a track on the desk, routed onto
/// the buses the request names. Each bus is written as a stem in the chosen
/// format and the program mix of the output buses is written as the operation's
/// output (preserving video when a source carries video and output is a video
/// container).
fn audio_route_operation(x: &Value) -> Result<Value, String> {
    use crate::studio_audio_mixer::Destination;
    let sources = x
        .get("sources")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("sources is required and must hold at least one source")?;
    let output = field(x, "output")?.to_owned();
    let format_opt = optional_str(x, "format")?;
    let out_fmt = AudioFormat::resolve_output(Path::new(&output), format_opt)?;
    let stem_fmt = match optional_str(x, "stem_format")? {
        Some(raw) => AudioFormat::parse_option(raw)?.unwrap_or(out_fmt),
        None => out_fmt,
    };
    let bitrate_opt = bitrate_from_input(x)?;
    if let Some(br) = bitrate_opt {
        if !out_fmt.uses_lossy_bitrate() && !stem_fmt.uses_lossy_bitrate() {
            out_fmt.validate_bitrate_kbps(br, None, true)?;
        } else {
            if out_fmt.uses_lossy_bitrate() {
                out_fmt.validate_bitrate_kbps(br, None, true)?;
            }
            if stem_fmt.uses_lossy_bitrate() {
                stem_fmt.validate_bitrate_kbps(br, None, true)?;
            }
        }
    }
    let top_track = optional_usize(x, "track", "audio_route")?;
    let downmix = optional_bool(x, "downmix", false)?;
    if top_track.is_some() && downmix {
        return Err("Cannot combine explicit track selection (`track`) with `downmix`".into());
    }
    refuse_parent_dir_segments(&output, "output")?;
    if Path::new(&output).exists() || Path::new(&output).symlink_metadata().is_ok() {
        return Err("Output must be a new path".into());
    }
    let stems_dir = match optional_str(x, "stems_dir")? {
        Some(raw) => {
            if raw.trim().is_empty() || raw.chars().any(char::is_control) {
                return Err("Invalid stems_dir: path must not be empty or blank".into());
            }
            refuse_parent_dir_segments(raw, "stems_dir")?;
            raw.to_owned()
        }
        None => Path::new(&output)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(|parent| parent.to_path_buf())
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    };
    let (bus_specs, bus_names, _) = parse_route_buses(x)?;
    if let Some(br) = bitrate_opt {
        let out_ch = bus_specs
            .iter()
            .filter(|b| b.destination == Destination::Output)
            .map(|b| b.channels)
            .max()
            .unwrap_or(2);
        if out_fmt.uses_lossy_bitrate() {
            out_fmt.validate_bitrate_kbps(br, Some(out_ch), true)?;
        }
        if stem_fmt.uses_lossy_bitrate() {
            for spec in &bus_specs {
                stem_fmt.validate_bitrate_kbps(br, Some(spec.channels), true)?;
            }
        }
    }
    // Validate every source item and every stem destination path BEFORE
    // decoding any media or writing any file.
    let norm_output = normalize_collision_path(Path::new(&output));
    let mut norm_sources = std::collections::BTreeSet::new();
    let mut parsed_sources: Vec<(String, Option<usize>, usize, f64, f64, bool)> =
        Vec::with_capacity(sources.len());
    for (index, item) in sources.iter().enumerate() {
        let ctx = format!("sources[{index}]");
        if !item.is_object() {
            return Err(format!("{ctx} must be a JSON object"));
        }
        let path = optional_str(item, "source")?
            .filter(|value| !value.trim().is_empty() && !value.chars().any(char::is_control))
            .ok_or_else(|| format!("{ctx} needs a source path"))?;
        refuse_parent_dir_segments(path, &format!("{ctx} source"))?;
        let norm_src = normalize_collision_path(Path::new(path));
        if path == output || norm_src == norm_output {
            return Err("Output must be a new path, distinct from the sources".into());
        }
        norm_sources.insert(norm_src);
        let track_idx = optional_usize(item, "track", &ctx)?;
        if track_idx.is_some() && downmix {
            return Err(format!(
                "{ctx} cannot combine explicit track selection (`track`) with `downmix`"
            ));
        }
        let bus = optional_usize(item, "bus", &ctx)?.unwrap_or(0);
        if bus >= bus_names.len() {
            return Err(format!("{ctx} routes to the missing bus {bus}"));
        }
        let gain_db = optional_f64(item, "gain_db", 0.0, &ctx)?;
        let pan = optional_f64(item, "pan", 0.0, &ctx)?;
        if !gain_db.is_finite() || gain_db.abs() > 24.0 {
            return Err(format!("{ctx} gain is outside +/- 24 dB"));
        }
        if !pan.is_finite() || pan.abs() > 1.0 {
            return Err(format!("{ctx} pan is outside +/- 1"));
        }
        let mute = optional_bool(item, "mute", false)
            .map_err(|_| format!("Invalid {ctx} mute: expected boolean"))?;
        parsed_sources.push((path.to_owned(), track_idx, bus, gain_db, pan, mute));
    }

    let stem_ext = stem_fmt.extension();
    let mut planned_stem_paths: Vec<String> = Vec::with_capacity(bus_names.len());
    let mut seen_stem_paths = std::collections::BTreeSet::new();
    for name in &bus_names {
        let stem_path = if stems_dir.is_empty() {
            format!("{name}.{stem_ext}")
        } else {
            format!("{stems_dir}/{name}.{stem_ext}")
        };
        let sp = Path::new(&stem_path);
        let norm_stem = normalize_collision_path(sp);
        if !seen_stem_paths.insert(norm_stem.clone()) {
            return Err(format!(
                "Stem output '{stem_path}' collides with another bus stem; bus names must produce distinct paths"
            ));
        }
        if norm_stem == norm_output {
            return Err(format!(
                "Stem output '{stem_path}' collides with program output '{output}'; choose a distinct output name, bus name, or stems_dir"
            ));
        }
        if norm_sources.contains(&norm_stem) {
            return Err(format!(
                "Stem output '{stem_path}' must be distinct from all source files"
            ));
        }
        if sp.exists() || sp.symlink_metadata().is_ok() {
            return Err(format!(
                "Stem output '{stem_path}' already exists; stem paths must be new files"
            ));
        }
        planned_stem_paths.push(stem_path);
    }
    let mut tracks: Vec<Soundtrack> = Vec::with_capacity(sources.len());
    let mut extra_source_tracks: Vec<Vec<Soundtrack>> = Vec::with_capacity(sources.len());
    let mut source_paths: Vec<String> = Vec::with_capacity(sources.len());
    let mut preserved_compressed = None;
    let mut preserved_decoded = None;
    for (index, (path, track_idx, _, _, _, _)) in parsed_sources.iter().enumerate() {
        source_paths.push(path.clone());
        let program = read_media(Path::new(path)).map_err(|e| format!("sources[{index}]: {e}"))?;
        if preserved_compressed.is_none() && preserved_decoded.is_none() {
            preserved_compressed = program.video_compressed;
            preserved_decoded = program.video_decoded;
        }
        let mut audio_tracks = program.audio;
        if audio_tracks.is_empty() {
            return Err(format!("sources[{index}] has no audio"));
        }
        let eff_track = (*track_idx).or(top_track);
        let track = if let Some(idx) = eff_track {
            if idx >= audio_tracks.len() {
                return Err(format!("sources[{index}] does not have audio track {idx}"));
            }
            let picked = audio_tracks.swap_remove(idx);
            extra_source_tracks.push(Vec::new());
            picked
        } else if downmix && audio_tracks.len() > 1 {
            let mixed = downmix_soundtracks(&audio_tracks)
                .map_err(|e| format!("sources[{index}]: {e}"))?;
            extra_source_tracks.push(Vec::new());
            mixed
        } else {
            let primary = audio_tracks.remove(0);
            extra_source_tracks.push(audio_tracks);
            primary
        };
        if track.frames() == 0 || track.samples.iter().any(|value| !value.is_finite()) {
            return Err(format!("sources[{index}] is empty or nonfinite"));
        }
        tracks.push(track);
    }
    let extra_layers = extra_source_tracks.iter().map(Vec::len).max().unwrap_or(0);
    if extra_layers > 0 && !out_fmt.supports_multi_track() {
        let total_tracks = 1 + extra_layers;
        return Err(format!(
            "Output format '{}' supports only 1 audio stream, but routed sources contain {total_tracks} audio tracks; choose a multi-track container (mkv, mp4, mov, m4a, alac, ogg, opus), select a single track (`track`), or set `downmix` to true",
            out_fmt.extension()
        ));
    }
    let sample_rate = tracks[0].sample_rate;
    for (index, track) in tracks.iter().enumerate().skip(1) {
        if track.sample_rate != sample_rate {
            return Err(format!("sources[{index}] has a different sample rate"));
        }
    }
    // Preserved secondary tracks ride through the same desk at the program
    // rate, so they are held to it as well; a mismatched extra would otherwise
    // mix at its own rate and land in the output at the wrong speed.
    for (index, extras) in extra_source_tracks.iter().enumerate() {
        for (layer, track) in extras.iter().enumerate() {
            if track.sample_rate != sample_rate {
                return Err(format!(
                    "sources[{index}] audio track {} has a different sample rate",
                    layer + 2
                ));
            }
        }
    }
    let frames = tracks.iter().map(|track| track.frames()).max().unwrap_or(0);
    let mut source_route_specs: Vec<(usize, f64, f64, bool)> = Vec::with_capacity(tracks.len());
    let mut mixer = Mixer::new(sample_rate);
    for spec in &bus_specs {
        mixer.add_bus(spec.clone()).map_err(|e| e.to_string())?;
    }
    for (index, track) in tracks.iter().enumerate() {
        let (_, _, bus, gain_db, pan, mute) = parsed_sources[index];
        source_route_specs.push((bus, gain_db, pan, mute));
        mixer
            .add_track(TrackSettings {
                name: format!("source-{}", index + 1),
                channels: track.channels,
                gain_db,
                pan,
                mute,
                solo: false,
                sync_offset_ms: 0.0,
                eq: EqSettings::default(),
                gate: None,
                compressor: None,
                routes: vec![Route::post_fader(bus, 0.0)],
                ..TrackSettings::default()
            })
            .map_err(|e| e.to_string())?;
    }
    // Every source is padded to the longest length so the desk mixes one
    // block per track.
    let blocks: Vec<Block> = tracks
        .iter()
        .map(|track| {
            let mut samples = track.samples.clone();
            samples.resize(frames * track.channels, 0.0);
            Block::new(track.channels, samples).map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, String>>()?;
    let report = mixer.mix(&blocks).map_err(|e| e.to_string())?;

    let mut program_track =
        Soundtrack::new(sample_rate, report.output.channels(), report.output.samples().to_vec());
    program_track.language = tracks[0].language;
    program_track.name = if tracks[0].name.is_empty() {
        "Program".to_owned()
    } else {
        tracks[0].name.clone()
    };
    let mut out_audio = vec![program_track];

    // Preserve secondary audio tracks from multi-track sources by routing each
    // additional track index through the same bus configuration in parallel.
    if extra_layers > 0 {
        let layer_indices: Vec<usize> = (0..extra_layers).collect();
        let topology = active_topology(false);
        let (layer_results, _receipt) = parallel_map(
            &topology,
            "audio_route_tracks",
            &layer_indices,
            |&layer_idx| -> Result<Option<Soundtrack>, String> {
                let mut layer_tracks: Vec<(usize, &Soundtrack)> = Vec::new();
                for (src_idx, extras) in extra_source_tracks.iter().enumerate() {
                    if let Some(tr) = extras.get(layer_idx) {
                        layer_tracks.push((src_idx, tr));
                    }
                }
                if layer_tracks.is_empty() {
                    return Ok(None);
                }
                let layer_rate = layer_tracks[0].1.sample_rate;
                let layer_frames = layer_tracks
                    .iter()
                    .map(|(_, tr)| tr.frames())
                    .max()
                    .unwrap_or(0);
                let mut sub_mixer = Mixer::new(layer_rate);
                for spec in &bus_specs {
                    sub_mixer.add_bus(spec.clone()).map_err(|e| e.to_string())?;
                }
                let mut sub_blocks = Vec::with_capacity(layer_tracks.len());
                for (src_idx, tr) in &layer_tracks {
                    let (bus, gain_db, pan, mute) = source_route_specs[*src_idx];
                    sub_mixer
                        .add_track(TrackSettings {
                            name: format!("source-{}-track-{}", src_idx + 1, layer_idx + 2),
                            channels: tr.channels,
                            gain_db,
                            pan,
                            mute,
                            solo: false,
                            sync_offset_ms: 0.0,
                            eq: EqSettings::default(),
                            gate: None,
                            compressor: None,
                            routes: vec![Route::post_fader(bus, 0.0)],
                            ..TrackSettings::default()
                        })
                        .map_err(|e| e.to_string())?;
                    let mut samples = tr.samples.clone();
                    samples.resize(layer_frames * tr.channels, 0.0);
                    sub_blocks
                        .push(Block::new(tr.channels, samples).map_err(|e| e.to_string())?);
                }
                let sub_report = sub_mixer.mix(&sub_blocks).map_err(|e| e.to_string())?;
                let mut routed = Soundtrack::new(
                    layer_rate,
                    sub_report.output.channels(),
                    sub_report.output.samples().to_vec(),
                );
                routed.language = layer_tracks[0].1.language;
                routed.name = layer_tracks[0].1.name.clone();
                Ok(Some(routed))
            },
        );
        for res in layer_results {
            if let Some(tr) = res? {
                out_audio.push(tr);
            }
        }
    }

    let stem_bitrate = if stem_fmt.uses_lossy_bitrate() {
        bitrate_opt.unwrap_or(0)
    } else {
        0
    };
    let mut stems = Vec::with_capacity(bus_names.len());
    let mut written_stem_paths: Vec<std::path::PathBuf> = Vec::with_capacity(bus_names.len());
    for (index, name) in bus_names.iter().enumerate() {
        let signal = &report.bus_signals[index];
        let stem_path = &planned_stem_paths[index];
        let sp = Path::new(stem_path);
        if sp.exists() || sp.symlink_metadata().is_ok() {
            for p in &written_stem_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Stem output '{stem_path}' already exists; stem paths must be new files"
            ));
        }
        let mut stem = Soundtrack::new(sample_rate, signal.channels(), signal.samples().to_vec());
        stem.language = tracks[0].language;
        stem.name = name.clone();
        let loudness = crate::audio_mastering::measure(&stem);
        if let Err(err) = write_media(
            sp,
            &MediaProgram::audio_only(vec![stem]),
            Some(stem_ext),
            stem_bitrate,
        ) {
            for p in &written_stem_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        written_stem_paths.push(std::path::PathBuf::from(stem_path));
        stems.push(json!({
            "name": name,
            "output": stem_path,
            "format": stem_ext,
            "frames": signal.frames(),
            "channels": signal.channels(),
            "peak": signal.peak(),
            "loudness_lufs": loudness.integrated,
        }));
    }

    let out_program = MediaProgram {
        video_compressed: preserved_compressed,
        video_decoded: preserved_decoded,
        audio: out_audio,
    };
    let out_bitrate = if out_fmt.uses_lossy_bitrate() {
        bitrate_opt.unwrap_or(0)
    } else {
        0
    };
    let source_refs: Vec<&str> = source_paths.iter().map(String::as_str).collect();
    match save_program_with_bitrate(
        x,
        &out_program,
        &source_refs,
        out_bitrate,
        json!({
            "source_count": tracks.len(),
            "bus_count": bus_names.len(),
            "stem_format": stem_ext,
            "output_lufs": report.output_loudness.integrated_lufs,
            "output_limiter_reduction_db": report.output_gain_reduction_db,
            "buses": stems,
        }),
    ) {
        Ok(val) => Ok(val),
        Err(err) => {
            for p in &written_stem_paths {
                let _ = std::fs::remove_file(p);
            }
            Err(err)
        }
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
    refuse_parent_dir_segments(output, "output")?;
    if Path::new(output).exists()
        || Path::new(output).symlink_metadata().is_ok()
        || sources.iter().any(|source| source == output)
    {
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
    let mut mixer_detail: Option<Value> = None;
    let mut pending_monitor: Option<(std::path::PathBuf, Soundtrack)> = None;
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
            let source_refs: Vec<&str> = sources.iter().map(String::as_str).collect();
            let track_count = loaded.iter().map(|(_, index, _)| *index).max().unwrap_or(0) + 1;
            let mut output_tracks = Vec::with_capacity(track_count);
            let mut track_details = Vec::with_capacity(track_count);
            for track_index in 0..track_count {
                let reference = &loaded
                    .iter()
                    .find(|(_, index, _)| *index == track_index)
                    .ok_or("Missing mixer track")?
                    .2;
                let rate = reference.sample_rate;
                let bus_channels = loaded
                    .iter()
                    .filter(|(_, index, _)| *index == track_index)
                    .map(|(_, _, s)| s.channels)
                    .max()
                    .unwrap_or(reference.channels);
                let buses = parse_buses(x, bus_channels)?;
                let default_bus = buses
                    .iter()
                    .position(|bus| bus.destination == Destination::Output)
                    .ok_or("Mixer requires an output bus")?;
                let mut inputs = Vec::new();
                let mut members = loaded
                    .iter()
                    .filter(|(_, index, _)| *index == track_index);
                for (spec, _, sound) in &mut members {
                    if sound.sample_rate != rate {
                        return Err("Mixer tracks require matching sample rates".into());
                    }
                    let parsed = parse_track(spec, sound.channels, default_bus, x)?;
                    inputs.push((parsed, sound.clone()));
                }
                let (_report, output, mon, detail) = run_mixer_group(
                    rate,
                    bus_channels,
                    inputs,
                    x,
                    name == "mixer_widgets",
                    &source_refs,
                )?;
                if pending_monitor.is_none() {
                    pending_monitor = mon;
                }
                output_tracks.push(output);
                track_details.push(detail);
            }
            mixer_detail = Some(if track_details.len() == 1 {
                track_details.remove(0)
            } else {
                json!({"tracks": track_details, "track_count": output_tracks.len()})
            });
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
    let mut saved = media_save(x, &result, &sources)?;
    if let Some((mon_path, mon_sound)) = pending_monitor {
        if let Err(err) = write_wave(&mon_path, &mon_sound, WaveFormat::Float32) {
            if let Some(out_path) = saved["output"].as_str() {
                let _ = std::fs::remove_file(out_path);
            }
            return Err(err.to_string());
        }
    }
    if let Some(detail) = mixer_detail {
        saved["detail"] = detail;
    }
    Ok(saved)
}
