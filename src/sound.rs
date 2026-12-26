//! File-backed studio audio operations. All processing uses the product's
//! pure-Rust audio/container decoders, encoders, and signal engines; inputs
//! and outputs support WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC,
//! OGG, Opus, MP4, MKV, MOV, and legacy media containers.
use crate::audio_io::{read_media, write_media, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::studio_audio_mixer::{
    Block, BusSettings, EqBand, EqKind, EqSettings, Mixer, Route, TrackSettings,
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
    if name == "scene_transitions" {
        let options = TransitionOptions::parse(x)?;
        if options.style == "stinger" || x.get("stinger").is_some() || options.matte_kind != "none" {
            return Err("Stingers and track mattes require video sources".into());
        }
        let paths = [field(x, "source")?, field(x, "second")?];
        validate_new_output_path(field(x, "output")?, &paths)?;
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
    if clip.frames.is_empty() {
        if !output.to_ascii_lowercase().ends_with(".wav") {
            return Err("Audio-only output requires a .wav path".into());
        }
        crate::footage::write(Path::new(output), clip, bitrate)?;
    } else {
        write_video_container(output, clip, bitrate, x.get("bitrate_kbps").is_some())?;
    }
    Ok(
        json!({"output":output,"video_frames":clip.frames.len(),"audio_frames":clip.audio.iter().map(Soundtrack::frames).max().unwrap_or(0),"audio_tracks":clip.audio.len(),"width":clip.width,"height":clip.height}),
    )
}

/// The container the output path names. The unified container set is the
/// set the recording sink writes: MP4, hybrid MP4, fragmented MP4,
/// Matroska, QuickTime and MPEG transport streams, and WebM, which is a
/// Matroska profile. Any other extension is refused before any file is
/// written.
fn media_container(output: &str) -> Result<crate::container_recording::RecordingContainer, String> {
    let extension = Path::new(output)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .ok_or_else(|| "Output requires a path with a container extension".to_string())?;
    crate::container_recording::RecordingContainer::parse(&extension).ok_or_else(|| {
        format!(
            "Output requires a supported container path (mp4, hybrid_mp4, fmp4, mkv, mov, ts, m2ts, flv, webm), got .{extension}"
        )
    })
}

/// Feed every rendered picture and soundtrack to the selected muxer.
fn write_video_container(
    output: &str,
    clip: &crate::footage::Clip,
    bitrate_kbps: u32,
    explicit_bitrate: bool,
) -> Result<(), String> {
    let container = media_container(output)?;
    if clip.audio.len() > 1 && container == crate::container_recording::RecordingContainer::Flv {
        return Err("FLV supports one soundtrack. Choose a multi-track container.".into());
    }
    let audio_format = clip
        .audio
        .first()
        .map(|track| (track.sample_rate, track.channels));
    let mut options = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        clip.width,
        clip.height,
        clip.fps,
        bitrate_kbps,
        audio_format,
    );
    options.apply_registry(&crate::engine_cli::runtime_settings()?)?;
    if explicit_bitrate {
        options.video_bitrate_kbps = bitrate_kbps;
    }
    options.container = container;
    options.fps = clip.fps;
    if let Some(primary) = clip.audio.first() {
        options.primary_audio_name.clone_from(&primary.name);
        options.primary_audio_language = primary.language;
    }
    for (index, track) in clip.audio.iter().enumerate().skip(1) {
        options.extra_audio_tracks.push(crate::container_recording::ExtraAudioTrackConfig {
            name: if track.name.is_empty() {
                format!("Audio {}", index + 1)
            } else {
                track.name.clone()
            },
            language: track.language,
            sample_rate: track.sample_rate,
            channels: track.channels,
        });
    }
    let mut sink =
        crate::container_recording::ContainerMediaSink::create(Path::new(output), options)?;
    for frame in &clip.frames {
        let mut bgra = Vec::with_capacity(frame.len() / 3 * 4);
        for pixel in frame.chunks_exact(3) {
            bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]);
        }
        sink.push_bgra(&bgra)?;
    }
    if let Some(track) = clip.audio.first() {
        sink.push_audio(&track.samples)?;
    }
    for (index, track) in clip.audio.iter().skip(1).enumerate() {
        sink.push_extra_audio(index, &track.samples)?;
    }
    sink.finish()?;
    Ok(())
}

/// An optional nonnegative whole field of a request, when the request
/// carries it.
fn optional_u64(x: &Value, key: &str) -> Result<Option<u64>, String> {
    match x.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("Invalid {key}"))
            .map(Some),
    }
}

/// The color a fade dips into, from the hex form the program stores it in:
/// six hex digits for red, green and blue, or eight with an opacity byte.
fn transition_color(value: &str) -> Result<crate::scene_transitions::Color, String> {
    let digits = value
        .strip_prefix('#')
        .filter(|digits| digits.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("Invalid color {value}"))?;
    let byte = |range: std::ops::Range<usize>| -> Result<u8, String> {
        u8::from_str_radix(&digits[range], 16).map_err(|_| format!("Invalid color {value}"))
    };
    let (red, green, blue, alpha) = match digits.len() {
        6 => (byte(0..2)?, byte(2..4)?, byte(4..6)?, 255),
        8 => (byte(0..2)?, byte(2..4)?, byte(4..6)?, byte(6..8)?),
        _ => return Err(format!("Invalid color {value}")),
    };
    Ok(crate::scene_transitions::Color::from_rgba8([
        red, green, blue, alpha,
    ]))
}

struct TransitionOptions<'a> {
    style: &'a str,
    direction: crate::scene_transitions::Direction,
    softness_px: u32,
    color: Option<crate::scene_transitions::Color>,
    matte_kind: &'a str,
    matte_mode: crate::scene_transitions::TrackMatteMode,
    matte_invert: bool,
    easing: crate::scene_transitions::Easing,
    shape: crate::scene_transitions::AudioShape,
    duration: f64,
    stinger_point: Option<u64>,
    stinger_fade_in: Option<u64>,
    stinger_fade_out: Option<u64>,
    rate_control: Option<&'a str>,
    multipass: Option<&'a str>,
    max_bitrate_kbps: Option<u32>,
    qp_crf: Option<u8>,
    passes: Option<u8>,
}

impl<'a> TransitionOptions<'a> {
    // Defaults and requests share one parser. The clip paths are request-specific.
    fn parse(x: &'a Value) -> Result<Self, String> {
        use crate::scene_transitions::{AudioShape, Direction, Easing, TrackMatteMode, TransitionKind};
        let text = |key: &str, default: &'static str| {
            x.get(key).map_or(Ok(default), |v| {
                v.as_str().ok_or_else(|| format!("Invalid {key}"))
            })
        };
        let style = text("style", "cross_fade")?;
        if style != "stinger" && TransitionKind::parse(style).is_none() {
            return Err(format!("Unknown transition style {style}"));
        }
        let direction = Direction::parse(text("direction", "right")?)
            .ok_or("Unknown transition direction")?;
        let softness_px = u32::try_from(optional_u64(x, "softness_px")?.unwrap_or(0))
            .map_err(|_| "Invalid softness_px")?;
        let color = x.get("color").map(|_| transition_color(field(x, "color")?)).transpose()?;
        let matte_kind = text("matte", "none")?;
        if !matches!(
            matte_kind,
            "none" | "ramp" | "pattern" | "animated" | "side_by_side" | "stacked"
        ) {
            return Err(
                "The matte must be none, ramp, pattern, animated, side_by_side, or stacked".into(),
            );
        }
        let matte_mode = TrackMatteMode::parse(text("matte_mode", "luma")?)
            .ok_or("The matte_mode must be luma or alpha")?;
        let matte_invert = match x.get("matte_invert") {
            None => false,
            Some(v) => v.as_bool().ok_or("Invalid matte_invert")?,
        };
        let easing = Easing::parse(text("easing", "linear")?).ok_or("Unknown easing")?;
        let shape = AudioShape::parse(text("shape", "equal_power")?).ok_or("Unknown audio shape")?;
        let duration = number(x, "duration_seconds", 1.0)?;
        if duration < 0.0 {
            return Err("duration_seconds must be nonnegative".into());
        }
        if x.get("media").is_some_and(|v| !v.is_boolean()) {
            return Err("Invalid media flag".into());
        }
        if optional_u64(x, "bitrate_kbps")?.is_some_and(|rate| rate > u64::from(u32::MAX)) {
            return Err("Invalid bitrate_kbps".into());
        }
        let max_bitrate_kbps = optional_u64(x, "max_bitrate_kbps")?
            .map(|r| u32::try_from(r).map_err(|_| "Invalid max_bitrate_kbps".to_string()))
            .transpose()?;
        let qp_crf = optional_u64(x, "qp_crf")?
            .map(|v| {
                if v > 51 {
                    Err("qp_crf must be between 0 and 51".to_string())
                } else {
                    Ok(v as u8)
                }
            })
            .transpose()?;
        let passes = optional_u64(x, "passes")?
            .map(|v| match v {
                1 | 2 => Ok(v as u8),
                _ => Err("passes must be 1 or 2".to_string()),
            })
            .transpose()?;
        let rate_control = match x.get("rate_control") {
            None => None,
            Some(v) => {
                let rc = v.as_str().ok_or("Invalid rate_control")?;
                if !matches!(
                    rc,
                    "vbr" | "vbr_1pass" | "vbr_2pass" | "cbr" | "cqp" | "crf" | "lossless" | "abr"
                ) {
                    return Err(format!("Unknown rate_control {rc}"));
                }
                Some(rc)
            }
        };
        let multipass = match x.get("multipass") {
            None => None,
            Some(v) => {
                let mp = v.as_str().ok_or("Invalid multipass")?;
                if !matches!(mp, "single" | "quarter_res" | "full_res" | "two_pass" | "2pass") {
                    return Err(format!("Unknown multipass {mp}"));
                }
                Some(mp)
            }
        };
        if x.get("format").is_some() {
            let format = field(x, "format")?;
            if crate::container_recording::RecordingContainer::parse(format).is_none() {
                AudioFormat::parse_option(format)?;
            }
        }
        Ok(Self {
            style,
            direction,
            softness_px,
            color,
            matte_kind,
            matte_mode,
            matte_invert,
            easing,
            shape,
            duration,
            stinger_point: optional_u64(x, "stinger_point_ms")?,
            stinger_fade_in: optional_u64(x, "stinger_fade_in_ms")?,
            stinger_fade_out: optional_u64(x, "stinger_fade_out_ms")?,
            rate_control,
            multipass,
            max_bitrate_kbps,
            qp_crf,
            passes,
        })
    }
}

/// RAII reservation guard accounting scene transition working memory against
/// the shared R16 `memory_budget` residency ledger.
struct TransitionBudgetGuard {
    name: &'static str,
    reserved_bytes: u64,
}

impl TransitionBudgetGuard {
    fn reserve(name: &'static str, bytes: u64, accel_bytes: u64) -> Result<Self, String> {
        let policy = crate::memory_budget::shared_policy();
        let ceiling = policy.system_ceiling();
        if !policy.mode.is_yolo() && ceiling != crate::memory_budget::UNBOUNDED_CEILING && bytes > ceiling {
            return Err(format!(
                "Scene transition working memory ({bytes} bytes) exceeds {} mode ceiling ({ceiling} bytes); select Performance or YOLO mode or raise ceiling",
                policy.mode.label()
            ));
        }
        let effective_accel = if policy.accelerator_ceiling() > 0 {
            accel_bytes
        } else {
            0
        };
        if let Err(failure) = crate::memory_budget::load_shared(name, bytes, effective_accel) {
            if !policy.mode.is_yolo() {
                return Err(format!(
                    "Scene transition memory reservation ({bytes} bytes) exceeds {} mode budget ({} bytes ceiling, {} resident); select Performance or YOLO mode or raise ceiling",
                    policy.mode.label(),
                    failure.ceiling,
                    failure.resident
                ));
            }
        }
        Ok(Self {
            name,
            reserved_bytes: bytes,
        })
    }
}

impl Drop for TransitionBudgetGuard {
    fn drop(&mut self) {
        let _ = crate::memory_budget::unload_shared(self.name);
    }
}

/// Load a stinger or animated matte video clip as 16-bit RGBA `Picture`s while
/// strictly enforcing the active R16 memory budget.
fn load_stinger_clip_budgeted(
    path: &str,
    budget_limit: u64,
    label: &str,
) -> Result<(crate::scene_transitions::StingerClip, u64), String> {
    let mut stream = crate::footage::VideoFrameStream::open(Path::new(path), budget_limit)?;
    let meta = stream.meta().clone();
    if meta.frame_count == 0 || meta.width == 0 || meta.height == 0 {
        return Err(format!("The {label} clip holds no pictures"));
    }
    let pic_bytes = (meta.width as u64)
        .saturating_mul(meta.height as u64)
        .saturating_mul(8);
    let total_bytes = pic_bytes.saturating_mul(meta.frame_count as u64);
    if budget_limit != crate::memory_budget::UNBOUNDED_CEILING && total_bytes > budget_limit {
        return Err(format!(
            "The {label} clip ({total_bytes} bytes in 16-bit RGBA) exceeds active memory budget ({budget_limit} bytes); switch to Performance or YOLO mode"
        ));
    }
    let mut pictures = Vec::with_capacity(meta.frame_count);
    while let Some(pic) = stream.next_picture()? {
        pictures.push(pic);
    }
    if pictures.is_empty() {
        return Err(format!("The {label} clip holds no pictures"));
    }
    if meta.fps.0 == 0 || meta.fps.1 == 0 {
        return Err(format!("The {label} clip has an invalid frame rate"));
    }
    let rate = f64::from(meta.fps.0) / f64::from(meta.fps.1);
    let frame_duration_ms = (1000.0 / rate).round().max(1.0) as u64;
    let clip = crate::scene_transitions::StingerClip::new(pictures, frame_duration_ms)
        .map_err(|e| e.to_string())?;
    Ok((clip, total_bytes))
}

fn run_streaming_scene_transition(x: &Value) -> Result<Value, String> {
    use crate::container_recording::{ContainerEncodeOptions, ContainerMediaSink, ExtraAudioTrackConfig, RecordingContainer};
    use crate::media_pipeline::h264::{TwoPassAnalyzer, TwoPassResolution};
    use crate::scene_transitions::{
        AudioPlan, LumaMatte, Picture, SceneChange, StingerSettings, TrackMatte, Transition,
        TransitionKind,
    };

    let first_path = field(x, "source")?;
    let second_path = field(x, "second")?;
    let mut sources: Vec<String> = vec![first_path.into(), second_path.into()];
    let TransitionOptions {
        style,
        direction,
        softness_px,
        color,
        matte_kind,
        matte_mode,
        matte_invert,
        easing,
        shape,
        duration,
        stinger_point,
        stinger_fade_in,
        stinger_fade_out,
        rate_control,
        multipass,
        max_bitrate_kbps,
        qp_crf,
        passes,
    } = TransitionOptions::parse(x)?;
    let stinger_style = style == "stinger";
    let luma_wipe_style = matches!(style, "luma_wipe" | "lumawipe");
    let stinger_path = x.get("stinger").map(|_| field(x, "stinger")).transpose()?;
    let matte_clip_path = x
        .get("matte_clip")
        .or_else(|| x.get("matte_path"))
        .map(|v| {
            v.as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Invalid matte_clip".to_string())
        })
        .transpose()?;
    if stinger_style && stinger_path.is_none() {
        return Err("The stinger style requires a stinger clip".into());
    }
    if !stinger_style && stinger_path.is_some() {
        return Err("A stinger clip applies to the stinger style".into());
    }
    if !stinger_style && !luma_wipe_style && matte_kind != "none" {
        return Err("A track matte applies to the stinger or luma_wipe style".into());
    }
    if matches!(matte_kind, "pattern" | "animated") && matte_clip_path.is_none() {
        return Err(format!("The {matte_kind} matte requires a matte_clip path"));
    }
    if let Some(path) = stinger_path {
        refuse_parent_dir_segments(path, "stinger")?;
        sources.push(path.to_owned());
    }
    if let Some(path) = matte_clip_path {
        refuse_parent_dir_segments(path, "matte_clip")?;
        sources.push(path.to_owned());
    }
    refuse_parent_dir_segments(first_path, "source")?;
    refuse_parent_dir_segments(second_path, "second")?;
    let output = field(x, "output")?;
    refuse_parent_dir_segments(output, "output")?;
    let container = media_container(output)?;
    if let Some(format) = x.get("format").and_then(Value::as_str) {
        if format != "auto" && RecordingContainer::parse(format) != Some(container) {
            return Err("The video format must match the output container".into());
        }
    }
    validate_new_output_path(output, &sources.iter().map(String::as_str).collect::<Vec<_>>())?;

    // Enforce R16 resource budget policy (Standard 50% RAM ceiling / Performance / YOLO).
    let policy = crate::memory_budget::shared_policy();
    let ceiling = policy.system_ceiling();

    let first_stream = crate::footage::VideoFrameStream::open(Path::new(first_path), ceiling)?;
    let second_stream = crate::footage::VideoFrameStream::open(Path::new(second_path), ceiling)?;
    let first_meta = first_stream.meta().clone();
    let second_meta = second_stream.meta().clone();
    if first_meta.width != second_meta.width
        || first_meta.height != second_meta.height
        || first_meta.fps != second_meta.fps
    {
        return Err("Video sources require matching dimensions and frame rates".into());
    }
    if first_meta.frame_count == 0 || second_meta.frame_count == 0 {
        return Err("Transition requires two video sources".into());
    }
    if first_meta.fps.0 == 0 || first_meta.fps.1 == 0 {
        return Err("Invalid frame rate".into());
    }
    drop(first_stream);
    drop(second_stream);

    let width = first_meta.width;
    let height = first_meta.height;
    let fps = first_meta.fps;
    let rate = f64::from(fps.0) / f64::from(fps.1);
    let frame_ms = 1000.0 / rate;
    let first_video_frames = first_meta.frame_count;
    let second_video_frames = second_meta.frame_count;

    // Reserve streaming working memory (input frame pair + output frame + encoder refs + stinger/matte).
    let pic16_bytes = (width as u64)
        .checked_mul(height as u64)
        .and_then(|p| p.checked_mul(8))
        .ok_or("Transition frame footprint overflow")?;
    let base_working_bytes = pic16_bytes.saturating_mul(4);
    let remaining_for_clips = if ceiling == crate::memory_budget::UNBOUNDED_CEILING {
        crate::memory_budget::UNBOUNDED_CEILING
    } else {
        ceiling.saturating_sub(base_working_bytes)
    };

    let (stinger_clip, stinger_bytes) = if stinger_style {
        let path = stinger_path.ok_or("The stinger style requires a stinger clip")?;
        let (clip, bytes) = load_stinger_clip_budgeted(path, remaining_for_clips, "stinger")?;
        (Some(clip), bytes)
    } else {
        (None, 0)
    };

    let remaining_for_matte = if remaining_for_clips == crate::memory_budget::UNBOUNDED_CEILING {
        crate::memory_budget::UNBOUNDED_CEILING
    } else {
        remaining_for_clips.saturating_sub(stinger_bytes)
    };
    let (matte_clip, matte_bytes) = if let Some(path) = matte_clip_path {
        let (clip, bytes) = load_stinger_clip_budgeted(path, remaining_for_matte, "matte")?;
        (Some(clip), bytes)
    } else {
        (None, 0)
    };

    let reserved_working_bytes = base_working_bytes
        .saturating_add(stinger_bytes)
        .saturating_add(matte_bytes);
    let _budget_guard = TransitionBudgetGuard::reserve(
        "scene_transitions",
        reserved_working_bytes,
        pic16_bytes.saturating_mul(3),
    )?;

    let (overlap, change_ms) = match &stinger_clip {
        Some(clip) => {
            let change_ms = clip.duration_ms();
            let span = (change_ms as f64 / frame_ms).ceil() as usize;
            (
                span.min(first_video_frames).min(second_video_frames),
                change_ms,
            )
        }
        None => {
            let overlap = ((duration * rate).round() as usize)
                .min(first_video_frames)
                .min(second_video_frames);
            let change_ms = ((overlap as f64) * frame_ms).round().max(1.0) as u64;
            (overlap, change_ms)
        }
    };

    let kind = if let Some(clip) = stinger_clip {
        let span_ms = ((overlap as f64) * frame_ms).round() as u64;
        let point = stinger_point
            .unwrap_or(change_ms / 2)
            .min(change_ms)
            .min(span_ms);
        let fade_in = stinger_fade_in.unwrap_or(change_ms / 4).min(change_ms);
        let fade_out = stinger_fade_out.unwrap_or(change_ms / 4).min(change_ms);
        let mut settings =
            StingerSettings::new(clip, point, fade_in, fade_out, AudioPlan::CrossFade(shape))
                .map_err(|e| e.to_string())?;
        let track_matte = match matte_kind {
            "none" => None,
            "ramp" => Some(TrackMatte::Ramp {
                direction,
                softness_px,
            }),
            "pattern" => {
                let mc = matte_clip.ok_or("Pattern matte requires matte_clip")?;
                Some(TrackMatte::Pattern {
                    picture: mc.frames()[0].clone(),
                    softness_px,
                })
            }
            "animated" => {
                let mc = matte_clip.ok_or("Animated track matte requires matte_clip")?;
                Some(TrackMatte::Animated {
                    clip: mc,
                    mode: matte_mode,
                    invert: matte_invert,
                })
            }
            "side_by_side" => Some(TrackMatte::SameFileSideBySide {
                mode: matte_mode,
                invert: matte_invert,
            }),
            "stacked" => Some(TrackMatte::SameFileStacked {
                mode: matte_mode,
                invert: matte_invert,
            }),
            _ => None,
        };
        if let Some(m) = track_matte {
            settings = settings.with_track_matte(m);
        }
        TransitionKind::Stinger { stinger: settings }
    } else {
        let mut kind = TransitionKind::parse(style)
            .ok_or_else(|| format!("Unknown transition style {style}"))?;
        match &mut kind {
            TransitionKind::Swipe {
                direction: d,
                softness_px: s,
            } => {
                *d = direction;
                *s = softness_px;
            }
            TransitionKind::Slide { direction: d } => *d = direction,
            TransitionKind::LumaWipe {
                matte,
                softness_px: s,
            } => {
                *matte = match matte_kind {
                    "pattern" => {
                        let mc = matte_clip.ok_or("Pattern matte requires matte_clip")?;
                        LumaMatte::Pattern(mc.frames()[0].clone())
                    }
                    "animated" => {
                        let mc = matte_clip.ok_or("Animated matte requires matte_clip")?;
                        LumaMatte::Animated(mc)
                    }
                    _ => LumaMatte::Ramp(direction),
                };
                *s = softness_px;
            }
            TransitionKind::FadeToColor { color: c } => {
                if let Some(color) = color {
                    *c = color;
                }
            }
            _ => {}
        }
        kind
    };

    let total_video_frames = first_video_frames
        .checked_add(second_video_frames)
        .and_then(|n| n.checked_sub(overlap))
        .ok_or("Transition length overflow")?;
    let lead_in = first_video_frames.saturating_sub(overlap);

    // Read soundtracks without decoding/retaining source video frames.
    let first_audio = crate::footage::read_audio_only(Path::new(first_path))?;
    let second_audio = crate::footage::read_audio_only(Path::new(second_path))?;
    if first_audio.len().max(second_audio.len()) > 1 && container == RecordingContainer::Flv {
        return Err("FLV supports one soundtrack. Choose a multi-track container.".into());
    }
    let mut mixed_audio = Vec::new();
    for track_index in 0..first_audio.len().max(second_audio.len()) {
        let a_track = first_audio.get(track_index);
        let b_track = second_audio.get(track_index);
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
        let overlap_samples = ((overlap as f64 / rate) * sample_rate as f64).round() as usize;
        let total_samples =
            ((total_video_frames as f64 / rate) * sample_rate as f64).round() as usize;
        let second_start = first_samples.saturating_sub(overlap_samples);
        let mut samples = output_samples(total_samples, channels)?;
        let plan = AudioPlan::CrossFade(shape);
        let audio_span_ms = ((overlap_samples as f64 / sample_rate as f64) * 1000.0)
            .round()
            .max(1.0) as u64;
        for frame in 0..total_samples {
            let (gain_a, gain_b) = if frame < second_start {
                (1.0, 0.0)
            } else if frame >= first_samples {
                (0.0, 1.0)
            } else {
                let raw_ms = (((frame - second_start) as f64 / sample_rate as f64) * 1000.0)
                    .round() as u64;
                let effective_ms = if easing == crate::scene_transitions::Easing::Linear {
                    raw_ms.min(audio_span_ms)
                } else {
                    let p = easing.apply((raw_ms as f64 / audio_span_ms as f64).clamp(0.0, 1.0));
                    (p * audio_span_ms as f64).round() as u64
                };
                let (left, right) = plan.gains(effective_ms, audio_span_ms);
                (
                    left as f64 / crate::scene_transitions::FULL_SCALE as f64,
                    right as f64 / crate::scene_transitions::FULL_SCALE as f64,
                )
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
        mixed_audio.push(soundtrack);
    }

    // Build container encode options from runtime settings + explicit request overrides.
    let explicit_bitrate = x.get("bitrate_kbps").is_some();
    let bitrate_kbps = u32::try_from(
        x.get("bitrate_kbps")
            .and_then(Value::as_u64)
            .unwrap_or(8000),
    )
    .map_err(|_| "Invalid bitrate_kbps")?;
    let audio_format = mixed_audio
        .first()
        .map(|track| (track.sample_rate, track.channels));
    let mut encode_opts = ContainerEncodeOptions::basic_default(
        container,
        width,
        height,
        fps,
        bitrate_kbps,
        audio_format,
    );
    encode_opts.apply_registry(&crate::engine_cli::runtime_settings()?)?;
    if explicit_bitrate {
        encode_opts.video_bitrate_kbps = bitrate_kbps;
    }
    if let Some(rc) = rate_control {
        encode_opts.rate_control = rc.to_owned();
    }
    if let Some(mp) = multipass {
        encode_opts.multipass = mp.to_owned();
    }
    if let Some(max_br) = max_bitrate_kbps {
        encode_opts.max_bitrate_kbps = (max_br > 0).then_some(max_br);
    }
    if let Some(q) = qp_crf {
        encode_opts.qp_crf = q;
    }
    if passes == Some(2) && encode_opts.multipass == "single" {
        encode_opts.multipass = "full_res".to_owned();
    } else if passes == Some(1) {
        encode_opts.multipass = "single".to_owned();
        if encode_opts.rate_control.eq_ignore_ascii_case("vbr_2pass") {
            encode_opts.rate_control = "vbr_1pass".to_owned();
        }
    }
    encode_opts.container = container;
    encode_opts.fps = fps;
    if let Some(primary) = mixed_audio.first() {
        encode_opts.primary_audio_name.clone_from(&primary.name);
        encode_opts.primary_audio_language = primary.language;
    }
    for (index, track) in mixed_audio.iter().enumerate().skip(1) {
        encode_opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
            name: if track.name.is_empty() {
                format!("Audio {}", index + 1)
            } else {
                track.name.clone()
            },
            language: track.language,
            sample_rate: track.sample_rate,
            channels: track.channels,
        });
    }

    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let two_pass_resolution = {
        let rc_l = encode_opts.rate_control.to_ascii_lowercase();
        let mp_l = encode_opts.multipass.to_ascii_lowercase();
        let is_h264_target = container != RecordingContainer::WebM
            && encode_opts.video_codec == crate::container_recording::RecordingVideoCodec::H264;
        if is_h264_target
            && !matches!(rc_l.as_str(), "cqp" | "crf" | "lossless")
            && (rc_l == "vbr_2pass"
                || matches!(mp_l.as_str(), "quarter_res" | "full_res" | "two_pass" | "2pass"))
        {
            Some(if mp_l == "quarter_res" {
                TwoPassResolution::QuarterRes
            } else {
                TwoPassResolution::FullRes
            })
        } else {
            None
        }
    };

    // Helper closure: stream all rendered 16-bit pictures (lead-in + overlap + tail)
    // in bounded O(1) resident memory, executing overlap frames via GPU/SIMD compute.
    let stream_all_frames =
        |visit: &mut dyn FnMut(&Picture) -> Result<(), String>| -> Result<Value, String> {
            let mut s1 = crate::footage::VideoFrameStream::open(Path::new(first_path), ceiling)?;
            let mut s2 = crate::footage::VideoFrameStream::open(Path::new(second_path), ceiling)?;
            let mut gpu_frames = 0usize;
            let mut simd_frames = 0usize;
            let mut scalar_frames = 0usize;
            let mut total_bytes = 0u64;
            let mut total_transfers = 0u64;
            let mut total_us = 0u64;
            let mut last_device = String::from("cpu:0");
            let mut last_engine = String::from("cpu-multicore");
            let mut last_threads = topology.active_workers(1);
            let mut any_fallback = false;
            let mut fallback_reason: Option<String> = None;

            for _ in 0..lead_in {
                let pic = s1
                    .next_picture()?
                    .ok_or("First video ended before transition lead-in completed")?;
                visit(&pic)?;
            }
            for i in 0..overlap {
                let from = s1
                    .next_picture()?
                    .ok_or("First video ended during transition overlap")?;
                let to = s2
                    .next_picture()?
                    .ok_or("Second video ended during transition overlap")?;
                let elapsed_ms = (i as f64 * frame_ms).round() as u64;
                let change = SceneChange::new(
                    from,
                    to,
                    Transition::with_easing(kind.clone(), change_ms, easing),
                )?;
                let (rendered, summary) =
                    crate::transition_compute::render_transition_frame(&topology, &change, elapsed_ms);
                gpu_frames += summary.gpu_frames;
                simd_frames += summary.simd_frames;
                scalar_frames += summary.scalar_frames;
                total_bytes += summary.receipt.bytes_processed;
                total_transfers += summary.receipt.host_device_transfers;
                total_us += summary.receipt.elapsed_us;
                last_device = summary.receipt.device_id;
                last_engine = summary.receipt.engine;
                last_threads = summary.receipt.threads;
                if summary.receipt.fallback_used {
                    any_fallback = true;
                    if fallback_reason.is_none() {
                        fallback_reason = summary.receipt.fallback_reason;
                    }
                }
                visit(&rendered)?;
            }
            while let Some(pic) = s2.next_picture()? {
                visit(&pic)?;
            }
            Ok(json!({
                "device": last_device,
                "device_id": last_device,
                "engine": last_engine,
                "threads": last_threads,
                "gpu_frames": gpu_frames,
                "simd_frames": simd_frames,
                "scalar_frames": scalar_frames,
                "bytes_processed": total_bytes,
                "host_device_transfers": total_transfers,
                "fallback_used": any_fallback,
                "fallback_reason": fallback_reason,
                "elapsed_us": total_us,
            }))
        };

    // Pass 1 (real streaming complexity analysis pass) when VBR 2-pass is active.
    if let Some(res) = two_pass_resolution {
        let mut analyzer = TwoPassAnalyzer::new(
            width,
            height,
            res,
            encode_opts.keyframe_interval_frames.max(1),
        );
        let _ = stream_all_frames(&mut |pic| {
            analyzer.analyze_rgba16(pic.samples());
            Ok(())
        })?;
        let rounded_fps = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1.max(1)))
            .max(1) as u32;
        let plan = analyzer.solve(
            rounded_fps,
            encode_opts.video_bitrate_kbps,
            encode_opts.max_bitrate_kbps,
            10,
            46,
        );
        encode_opts.two_pass_plan = Some(plan);
    }

    // Pass 2 (or Single Pass): stream 16-bit pictures directly into ContainerMediaSink.
    let mut sink = ContainerMediaSink::create(Path::new(output), encode_opts)?;
    let compute_receipt = stream_all_frames(&mut |pic| sink.push_rgba16(pic.samples()))?;
    if let Some(track) = mixed_audio.first() {
        sink.push_audio(&track.samples)?;
    }
    for (index, track) in mixed_audio.iter().skip(1).enumerate() {
        sink.push_extra_audio(index, &track.samples)?;
    }
    let encode_stats = sink.finish_with_stats()?;
    Ok(json!({
        "output": output,
        "video_frames": total_video_frames,
        "audio_frames": mixed_audio.iter().map(Soundtrack::frames).max().unwrap_or(0),
        "audio_tracks": mixed_audio.len(),
        "width": width,
        "height": height,
        "bit_depth": 16,
        "streaming": true,
        "resource_mode": policy.mode.key(),
        "memory_reserved_bytes": _budget_guard.reserved_bytes,
        "memory_ceiling_bytes": ceiling,
        "rate_control": encode_stats.rate_control,
        "multipass": encode_stats.multipass,
        "passes_executed": encode_stats.passes_executed,
        "pass1_analysis_frames": encode_stats.pass1_frames,
        "target_bitrate_kbps": encode_stats.target_bitrate_kbps,
        "max_bitrate_kbps": encode_stats.max_bitrate_kbps,
        "average_bitrate_kbps": encode_stats.average_bitrate_kbps,
        "peak_bitrate_kbps": encode_stats.peak_bitrate_kbps,
        "compute_receipt": compute_receipt,
    }))
}

pub(crate) fn validate_transition_defaults(x: &Value) -> Result<(), String> {
    TransitionOptions::parse(x).map(|_| ())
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
    if name == "scene_transitions" {
        return run_streaming_scene_transition(x);
    }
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
        "scene_transitions" => unreachable!("handled by streaming transition pipeline"),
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

#[cfg(test)]
mod transition_tests {
    use super::*;

    #[test]
    fn scene_transition_preserves_two_independent_soundtracks_and_picture_rate() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("scene-transition-tracks");
        let make_clip = |name: &str, level, swap: bool| {
            let path = data.path.join(name);
            let track = |audible: bool| {
                let samples = (0..16_016).map(|i| {
                    if audible { (i as f32 * 0.08).sin() * 0.4 } else { 0.0 }
                }).collect();
                Soundtrack::new(48_000, 1, samples)
            };
            let mut english = track(!swap);
            english.language = *b"eng";
            english.name = "Program".into();
            let mut french = track(swap);
            french.language = *b"fra";
            french.name = "French".into();
            let clip = crate::footage::Clip {
                width: 64, height: 32, fps: (30_000, 1_001),
                frames: vec![vec![level; 64 * 32 * 3]; 10],
                // Change the input order as well as which channel is audible.
                audio: if swap { vec![english, french] } else { vec![french, english] },
            };
            crate::footage::write(&path, &clip, 800).unwrap();
            path
        };
        let first = make_clip("first.mp4", 48, false);
        let second = make_clip("second.mp4", 180, true);
        let output = data.path.join("mix.mp4");
        let request = json!({"source": first, "second": second, "output": output,
            "style": "slide", "duration_seconds": 0.134, "bitrate_kbps": 800});
        let receipt = crate::engine_cli::operation("scene_transitions", &request.to_string()).unwrap();
        assert_eq!(receipt["audio_tracks"], 2);
        let result = crate::footage::read(&output).unwrap();
        assert_eq!(result.frames.len(), 16);
        assert_eq!(result.fps.0 as u64 * 1001, result.fps.1 as u64 * 30_000);
        assert_eq!(result.audio.len(), 2);
        assert_eq!(result.audio[0].name, "Program");
        assert_eq!(result.audio[0].language, *b"eng");
        assert_eq!(result.audio[1].name, "French");
        assert_eq!(result.audio[1].language, *b"fra");
        for (i, track) in result.audio.iter().enumerate() {
            let peak = |range: std::ops::Range<usize>| {
                track.samples[range.start * track.channels..range.end * track.channels]
                    .iter().map(|v| v.abs()).fold(0.0, f32::max)
            };
            let (early, late) = (peak(4000..8000), peak(19_000..23_000));
            let (active, silent) = if i == 0 { (early, late) } else { (late, early) };
            assert!(active > 0.05 && silent < 0.01, "track {i}: {early}, {late}");
        }
    }
}
