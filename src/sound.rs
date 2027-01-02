//! File-backed studio audio operations. All processing uses the product's
//! pure-Rust audio/container decoders, encoders, and signal engines; inputs
//! and outputs support WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC,
//! OGG, Opus, MP4, MKV, MOV, and legacy media containers.
use crate::audio_io::{
    read_media, read_media_container_order, write_media, write_media_preserving_order,
    MediaProgram,
};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::studio_audio_mixer::{
    channel_side, downmix_frame_to_mono, pan_gains, Block, BusSettings, ChannelSide, EqBand,
    EqKind, EqSettings, Mixer, PanLaw, Route, TrackSettings,
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::path::Path;

mod remap;
pub(crate) use remap::{validate_remap_options, KeyframeMotionConvolver};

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
fn parse_optional_bool(x: &Value, key: &str, default: bool) -> Result<bool, String> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("Invalid {key}: expected boolean")),
    }
}
fn parse_mixer_balance(x: &Value) -> Result<f64, String> {
    let has_pan = x.get("pan").is_some_and(|v| !v.is_null());
    let has_balance = x.get("balance").is_some_and(|v| !v.is_null());
    let val = if has_balance {
        let b = number(x, "balance", 0.0)?;
        if has_pan {
            let p = number(x, "pan", 0.0)?;
            if (b - p).abs() > 1e-9 {
                return Err("Specify either balance or pan, or matching values".into());
            }
        }
        b
    } else {
        number(x, "pan", 0.0)?
    };
    if !(-1.0..=1.0).contains(&val) {
        return Err("balance/pan must be between -1.0 and 1.0".into());
    }
    Ok(val)
}
fn parse_mixer_pan_law(x: &Value) -> Result<PanLaw, String> {
    match x.get("pan_law") {
        None | Some(Value::Null) => Ok(PanLaw::Balance),
        Some(v) => {
            let raw = v
                .as_str()
                .ok_or("Invalid pan_law: expected balance, constant_power, or equal_power_balance")?;
            PanLaw::parse(raw).ok_or_else(|| {
                format!(
                    "Unknown pan_law {raw:?}; use one of: balance, constant_power, equal_power_balance"
                )
            })
        }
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
/// Read the runtime settings of one speech-boost derivation from a request.
///
/// Every field is optional and every one of them reaches the derivation, so
/// nothing about the extra track is fixed at build time. The settings registry
/// carries the same fields under the same names, and the ranges the registry
/// enforces are the ranges this parser accepts: a band with no width, a gate
/// with its ceiling under its floor or a frequency above the Nyquist limit of
/// the track is refused by the derivation itself.
fn parse_speech_boost_settings(
    x: &Value,
) -> Result<crate::speech_boost::SpeechBoostSettings, String> {
    let ctx = "speech_boost";
    let language = match optional_str(x, "language")? {
        None => *b"eng",
        Some(raw) => {
            let trimmed = raw.trim();
            let bytes = trimmed.as_bytes();
            if bytes.len() != 3 || !bytes.iter().all(|b| b.is_ascii_alphabetic()) {
                return Err(format!(
                    "Invalid {ctx} language {raw:?}: expected three letters"
                ));
            }
            let mut code = *b"eng";
            code.copy_from_slice(bytes);
            code
        }
    };
    let settings = crate::speech_boost::SpeechBoostSettings {
        enabled: optional_bool(x, "enabled", true)?,
        boost_db: optional_f64(x, "boost_db", 6.0, ctx)?,
        band_center_hz: optional_f64(x, "band_center_hz", 1_800.0, ctx)?,
        band_width_hz: optional_f64(x, "band_width_hz", 2_400.0, ctx)?,
        reduction_db: optional_f64(x, "reduction_db", 9.0, ctx)?,
        band_low_hz: optional_f64(x, "band_low_hz", 120.0, ctx)?,
        band_high_hz: optional_f64(x, "band_high_hz", 8_000.0, ctx)?,
        gate_floor_db: optional_f64(x, "gate_floor_db", -6.0, ctx)?,
        gate_ceiling_db: optional_f64(x, "gate_ceiling_db", 6.0, ctx)?,
        analysis_ms: optional_f64(x, "analysis_ms", 10.0, ctx)?,
        modulation_window_ms: optional_f64(x, "modulation_window_ms", 120.0, ctx)?,
        modulation_floor: optional_f64(x, "modulation_floor", 0.08, ctx)?,
        modulation_ceiling: optional_f64(x, "modulation_ceiling", 0.25, ctx)?,
        attack_ms: optional_f64(x, "attack_ms", 20.0, ctx)?,
        release_ms: optional_f64(x, "release_ms", 200.0, ctx)?,
        rumble_cutoff_hz: optional_f64(x, "rumble_cutoff_hz", 0.0, ctx)?,
        hum_frequency_hz: optional_f64(x, "hum_frequency_hz", 0.0, ctx)?,
        hum_harmonics: optional_usize(x, "hum_harmonics", ctx)?.unwrap_or(2),
        hum_resonance: optional_f64(x, "hum_resonance", 20.0, ctx)?,
        presence_frequency_hz: optional_f64(x, "presence_frequency_hz", 0.0, ctx)?,
        presence_gain_db: optional_f64(x, "presence_gain_db", 0.0, ctx)?,
        trim_db: optional_f64(x, "trim_db", 0.0, ctx)?,
        limit: optional_bool(x, "limit", true)?,
        ceiling_db: sound_level(x, "ceiling_db", -1.0)?,
        limiter_attack_ms: optional_f64(x, "limiter_attack_ms", 0.5, ctx)?,
        limiter_release_ms: optional_f64(x, "limiter_release_ms", 120.0, ctx)?,
        limiter_lookahead_ms: optional_f64(x, "limiter_lookahead_ms", 5.0, ctx)?,
        name: optional_str(x, "name")?
            .unwrap_or("Speech Boost")
            .trim()
            .to_owned(),
        language,
    };
    crate::speech_boost::validate_structure(&settings).map_err(|e| e.to_string())?;
    Ok(settings)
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
        "audio_loudness" | "live_voice_chain" => {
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
            let track_opt = optional_usize(&x, "track", name)?;
            let downmix = optional_bool(&x, "downmix", false)?;
            if track_opt.is_some() && downmix {
                return Err(
                    "Cannot combine explicit track selection (`track`) with `downmix`".into(),
                );
            }
            if name == "live_voice_chain" {
                disc_library::live_voice_chain::VoiceChainSettings::from_values(values)?;
                return Ok(());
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
        "speech_boost" => {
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
            let _ = optional_usize(&x, "track", "speech_boost")?;
            let _ = parse_speech_boost_settings(&x)?;
            Ok(())
        }
        "spoken_language" => {
            let _ = parse_spoken_language_request(&x)?;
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
fn save_program_preserving_order(
    x: &Value,
    program: &MediaProgram,
    default_flags: &[bool],
    extra_sources: &[&str],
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
    let out_fmt = AudioFormat::resolve_output(destination, format_opt)?;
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
    let receipt =
        write_media_preserving_order(destination, program, default_flags, format_opt, out_bitrate)?;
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
    let bytes = (count as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or("Output buffer byte count overflows memory accounting")?;
    let policy = disc_library::memory_budget::shared_system_policy();
    if !policy.mode.is_yolo() && policy.bounded() && bytes > policy.system_ceiling() {
        return Err(format!(
            "Mixer output buffer ({frames} frames x {channels} ch) requires {bytes} bytes, exceeding the active {} memory budget ceiling ({} bytes); reduce sync_offset_ms, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
            policy.mode.label(),
            policy.system_ceiling()
        ));
    }
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|err| format!("Output allocation failed ({bytes} bytes): {err}"))?;
    samples.resize(count, 0.0);
    Ok(samples)
}
/// Execute a file-backed audio workflow across any supported audio or media
/// container format; transitions and synchronization also take `second`.
pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    if matches!(
        name,
        "audio_loudness" | "audio_mastering" | "audio_route" | "audio_restoration"
    ) {
        let sources = std::iter::once(x).chain(x["sources"].as_array().into_iter().flatten());
        let (bytes, working) = sources
            .filter_map(|s| s["source"].as_str())
            .map(|p| crate::conversion_resources::audio_footprint(Path::new(p)))
            .fold((0u64, 0u64), |(bytes, fixed), (input, footprint)| {
                (bytes.saturating_add(input), fixed.saturating_add(footprint))
            });
        let profile =
            crate::conversion_resources::Profile::current(crate::memory_budget::shared_config());
        let job = profile.admit(working, usize::MAX, bytes)?;
        let mut result = job.schedule.run(|| operation_inner(name, x))?;
        // Keep operation responses reproducible between local and served
        // execution. The live free-memory sample belongs to budget status.
        let mut budget = job.receipt();
        budget.as_object_mut().unwrap().remove("headroom_bytes");
        result["resource_budget"] = budget;
        return Ok(result);
    }
    operation_inner(name, x)
}

fn operation_inner(name: &str, x: &Value) -> Result<Value, String> {
    // The loudness, mastering and routing workflows carry their own sources
    // and outputs; they never enter the media-operation gate.
    match name {
        "audio_loudness" => return audio_loudness_operation(x),
        "audio_mastering" => return audio_mastering_operation(x),
        "audio_route" => return audio_route_operation(x),
        "speech_boost" => return speech_boost_operation(x),
        "spoken_language" => return spoken_language_operation(x),
        "audio_ducking" => return audio_ducking_operation(x),
        "live_voice_chain" => return live_voice_chain_operation(x),
        "frame_interpolation" => return frame_interpolation_operation(x),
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
        || (name != "time_remap" && x.get("speed_points").is_some())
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
            crate::engine_cli::sync_memory_budget_settings()?;
            let pan = parse_mixer_balance(x)?;
            let pan_law = parse_mixer_pan_law(x)?;
            let mono_downmix = parse_optional_bool(x, "mono_downmix", false)?;
            let sync_offset_ms = number(x, "sync_offset_ms", 0.0)?;
            let smoothing_ms = number(x, "smoothing_ms", 0.0)?;
            if smoothing_ms < 0.0 {
                return Err("smoothing_ms must be non-negative".into());
            }
            let out_channels = match x.get("output_channels") {
                None | Some(Value::Null) => input.channels,
                Some(v) => {
                    let ch = v
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .ok_or("output_channels must be a positive integer")?;
                    ch
                }
            };
            let mut mixer = Mixer::new(input.sample_rate);
            let bus = mixer
                .add_bus(BusSettings {
                    channels: out_channels,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            check_gain(x, number(x, "gain_db", 0.0)?)?;
            let mut settings = TrackSettings {
                channels: input.channels,
                gain_db: number(x, "gain_db", 0.0)?,
                pan,
                pan_law,
                mono_downmix,
                smoothing_ms,
                mute: x["mute"].as_bool().unwrap_or(false),
                solo: x["solo"].as_bool().unwrap_or(false),
                sync_offset_ms,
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
                out_channels,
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
                crate::studio_mixer_widgets::gated_loudness_lufs(&mono, output.sample_rate)
            } else {
                report.output_loudness.integrated_lufs
            };
            save(
                x,
                &output,
                json!({
                    "true_peak": crate::studio_audio_mixer::true_peak(&report.output),
                    "loudness_lufs": loudness,
                    "balance": pan,
                    "pan_law": pan_law.as_str(),
                    "mono_downmix": mono_downmix,
                    "sync_offset_ms": sync_offset_ms,
                    "smoothing_ms": smoothing_ms,
                    "channels": out_channels,
                }),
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
        "time_remap" => remap::audio(x, input),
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

/// The live voice chain over every audio track of one audio or media file.
///
/// The chain takes the room noise out of the microphone, controls the
/// sibilance of the voice and rides the programme to its loudness target
/// under a true-peak ceiling. The preset is the base and every voice field
/// that is present overrides the part of the preset it belongs to.
fn live_voice_chain_operation(x: &Value) -> Result<Value, String> {
    use disc_library::live_voice_chain::{VoiceChain, VoiceChainSettings};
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
    let track_opt = optional_usize(x, "track", "live_voice_chain")?;
    let downmix = optional_bool(x, "downmix", false)?;
    if track_opt.is_some() && downmix {
        return Err("Cannot combine explicit track selection (`track`) with `downmix`".into());
    }
    let values = x
        .as_object()
        .ok_or("The live voice chain needs a set of fields")?;
    let settings = VoiceChainSettings::from_values(values).map_err(|e| e.to_string())?;

    let program = read_media(Path::new(source_path))?;
    let selected_tracks =
        resolve_operation_tracks(program.audio, track_opt, downmix, out_fmt)?;
    if let Some(br) = bitrate_opt {
        for tr in &selected_tracks {
            out_fmt.validate_bitrate_kbps(br, Some(tr.channels), true)?;
        }
    }

    let topology = active_topology(crate::overrides::accelerators_enabled());
    let (results, _receipt) = parallel_map(
        &topology,
        "live_voice_chain",
        &selected_tracks,
        |input| -> Result<(Soundtrack, Value), String> {
            let mut samples: Vec<f64> = input.samples.iter().copied().map(f64::from).collect();
            let mut effective = settings.clone();
            // Narrowband recordings cannot carry a preset's full sibilance
            // band. Fit the crossover below Nyquist unless explicitly set.
            if !values.contains_key("voice_de_esser_split_hz") && effective.de_esser.enabled
                && effective.de_esser.split_hz >= f64::from(input.sample_rate) / 2.0 {
                effective.de_esser.split_hz = f64::from(input.sample_rate) * 0.375;
            }
            let mut chain = VoiceChain::new(input.sample_rate, input.channels, &effective)?;
            chain.process_recording_pcm(&mut samples)?;
            let report = chain.report();
            let detail = json!({
                "de_esser_split_hz": effective.de_esser.enabled.then_some(effective.de_esser.split_hz),
                "noise_floor_db": effective.noise.enabled.then_some(report.noise_floor_db),
                "noise_reduction_db": report.noise_reduction_db,
                "momentary_lufs": report.momentary_lufs,
                "short_term_lufs": report.short_term_lufs,
                "ride_db": report.ride_db,
                "limiter_db": report.limiter_db,
                "true_peak_dbtp": report.true_peak_dbtp,
                "limiter_peak_dbtp": effective.loudness.enabled.then_some(report.limiter_peak_dbtp),
                "sibilance_db": report.sibilance_db,
                "latency_samples": chain.latency(),
            });
            let mut out = Soundtrack::new(
                input.sample_rate,
                input.channels,
                samples.iter().map(|&value| value as f32).collect(),
            );
            out.language = input.language;
            out.name = input.name.clone();
            Ok((out, detail))
        },
    );

    let mut processed = Vec::with_capacity(results.len());
    let mut track_reports = Vec::with_capacity(results.len());
    for (idx, res) in results.into_iter().enumerate() {
        let (track, mut detail) = res?;
        detail["default"] = Value::Bool(idx == 0);
        processed.push(track);
        track_reports.push(detail);
    }
    if processed.is_empty() {
        return Err("Source has no audio".into());
    }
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
            "settings": settings.to_values(),
            "track_selection": track_opt,
            "downmix": downmix,
            "voice_preset": settings.preset.name(),
            "suppression_enabled": settings.noise.enabled,
            "suppression_strength": settings.noise.strength,
            "suppression_adaptation": settings.noise.adaptation,
            "suppression_quality": settings.noise.quality.name(),
            "de_esser_enabled": settings.de_esser.enabled,
            "de_esser_split_hz": settings.de_esser.split_hz,
            "de_esser_amount_db": settings.de_esser.range_db,
            "loudness_enabled": settings.loudness.enabled,
            "target_lufs": settings.loudness.target_lufs,
            "ceiling_dbtp": settings.loudness.ceiling_dbtp,
            "limiter_release_ms": settings.loudness.release_ms,
            "limiter_lookahead_ms": settings.loudness.lookahead_ms,
            "tracks": track_reports,
        }),
    )
}

// The encoder consumes Soundtrack's f32 PCM. Reuse the processing buffer for
// metering those exact samples so sub-sample differences in f64 calculations
// cannot change the report for identical PCM.
fn loudness_output_samples(worked: &mut [f64]) -> Vec<f32> {
    worked.iter_mut().map(|value| {
        let sample = *value as f32;
        *value = f64::from(sample);
        sample
    }).collect()
}

#[test]
fn loudness_meter_uses_the_samples_sent_to_the_encoder() {
    let mut work = [0.1, 0.1 + f64::EPSILON, -0.25, 0.0];
    let pcm = loudness_output_samples(&mut work);
    assert_eq!(pcm, [0.1_f32, 0.1_f32, -0.25, 0.0]);
    assert_eq!(work[0], work[1]);
    for (measured, sample) in work.into_iter().zip(pcm) {
        assert_eq!(measured, f64::from(sample));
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

    let topology = active_topology(crate::overrides::accelerators_enabled());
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
            let mut worked = if limit {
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
            let pcm = loudness_output_samples(&mut worked);
            let after =
                crate::planner::measure_soundtrack(&worked, input.channels, input.sample_rate)
                    .map_err(|e| e.to_string())?;
            if limit && after.true_peak.is_finite() && after.true_peak > ceiling_db + 1e-6 {
                return Err(format!(
                    "True-peak ceiling {ceiling_db:.2} dBTP was exceeded ({:.2} dBTP)",
                    after.true_peak
                ));
            }
            let mut out = Soundtrack::new(input.sample_rate, input.channels, pcm);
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

    let topology = active_topology(crate::overrides::accelerators_enabled());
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

/// The extra speech-boost track. The audio of the source is read and left
/// exactly as it was, one of its tracks is lifted in the dialogue band with
/// the noise and music around speech pulled down, and the result is written as
/// one more audio track beside the ones that were already there. Turning the
/// track off writes the source tracks and nothing else.
fn speech_boost_operation(x: &Value) -> Result<Value, String> {
    let ctx = "speech_boost";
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
    let settings = parse_speech_boost_settings(x)?;
    let track_index = optional_usize(x, "track", ctx)?.unwrap_or(0);
    let (program, mut defaults) = read_media_container_order(Path::new(source_path))?;
    if program.audio.is_empty() {
        return Err("Source has no audio".into());
    }
    if track_index >= program.audio.len() {
        return Err(format!(
            "The source carries {} audio tracks, so track {track_index} is not one of them",
            program.audio.len()
        ));
    }
    if let Some(br) = bitrate_opt {
        for track in &program.audio {
            out_fmt.validate_bitrate_kbps(br, Some(track.channels), true)?;
        }
    }
    if defaults.len() != program.audio.len() {
        defaults = (0..program.audio.len()).map(|idx| idx == 0).collect();
    } else if !defaults.iter().any(|&d| d) && !defaults.is_empty() {
        defaults[0] = true;
    }
    let source_track = &program.audio[track_index];
    crate::speech_boost::validate(&settings, source_track.sample_rate)?;
    let mut audio = program.audio.clone();
    let mut extra = json!(null);
    let mut measured = json!({
        "analysis_frames": 0,
        "speech_frames": 0,
        "mean_activity": 0.0,
        "peak_before_db": 0.0,
        "peak_after_db": 0.0,
        "true_peak_after_dbtp": 0.0,
        "limited": false,
        "max_gain_reduction_db": 0.0,
    });
    if settings.enabled {
        let (boosted, report) = crate::speech_boost::boost(source_track, &settings)?;
        let index = audio.len();
        audio.push(boosted);
        defaults.push(false);
        extra = json!(index);
        measured = json!({
            "analysis_frames": report.frames,
            "speech_frames": report.speech_frames,
            "mean_activity": report.mean_activity,
            "peak_before_db": report.peak_before_db,
            "peak_after_db": report.peak_after_db,
            "true_peak_after_dbtp": report.true_peak_after_dbtp,
            "limited": report.limited,
            "max_gain_reduction_db": report.max_gain_reduction_db,
        });
    }
    let default_track_index = defaults.iter().position(|&d| d).unwrap_or(0);
    let out_program = MediaProgram {
        video_compressed: program.video_compressed,
        video_decoded: program.video_decoded,
        audio,
    };
    let mut detail = json!({
        "enabled": settings.enabled,
        "source_track": track_index,
        "extra_track_index": extra,
        "default_track_index": default_track_index,
        "original_tracks": program.audio.len(),
        "track_name": settings.name,
        "language": String::from_utf8_lossy(&settings.language),
        "boost_db": settings.boost_db,
        "band_center_hz": settings.band_center_hz,
        "band_width_hz": settings.band_width_hz,
        "reduction_db": settings.reduction_db,
        "band_low_hz": settings.band_low_hz,
        "band_high_hz": settings.band_high_hz,
        "gate_floor_db": settings.gate_floor_db,
        "gate_ceiling_db": settings.gate_ceiling_db,
        "analysis_ms": settings.analysis_ms,
        "modulation_window_ms": settings.modulation_window_ms,
        "modulation_floor": settings.modulation_floor,
        "modulation_ceiling": settings.modulation_ceiling,
        "attack_ms": settings.attack_ms,
        "release_ms": settings.release_ms,
        "rumble_cutoff_hz": settings.rumble_cutoff_hz,
        "hum_frequency_hz": settings.hum_frequency_hz,
        "hum_harmonics": settings.hum_harmonics,
        "hum_resonance": settings.hum_resonance,
        "presence_frequency_hz": settings.presence_frequency_hz,
        "presence_gain_db": settings.presence_gain_db,
        "trim_db": settings.trim_db,
        "limit": settings.limit,
        "ceiling_db": settings.ceiling_db,
        "limiter_attack_ms": settings.limiter_attack_ms,
        "limiter_release_ms": settings.limiter_release_ms,
        "limiter_lookahead_ms": settings.limiter_lookahead_ms,
    });
    detail
        .as_object_mut()
        .ok_or("Invalid speech boost detail")?
        .extend(
            measured
                .as_object()
                .ok_or("Invalid speech boost measurement")?
                .clone(),
        );
    save_program_preserving_order(x, &out_program, &defaults, &[], detail)
}

/// The parameters every spoken-language request carries.
struct SpokenLanguageRequest {
    sources: Vec<String>,
    track: Option<usize>,
    minimum_confidence: f64,
    analysis_seconds: f64,
    window_seconds: f64,
    window_hop_seconds: f64,
    min_speech_seconds: f64,
    min_speech_share: f64,
    workers: usize,
    resource_mode: Option<disc_library::memory_budget::ResourceMode>,
    preferred: Vec<String>,
    policy: disc_library::spoken_language::selection::MismatchPolicy,
    policy_name: String,
    report: Option<String>,
}

fn parse_spoken_resource_mode(
    raw: &str,
) -> Result<Option<disc_library::memory_budget::ResourceMode>, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(None),
        "standard" => Ok(Some(disc_library::memory_budget::ResourceMode::Standard)),
        "performance" => Ok(Some(disc_library::memory_budget::ResourceMode::Performance)),
        "yolo" => Ok(Some(disc_library::memory_budget::ResourceMode::Yolo)),
        other => Err(format!(
            "Invalid resource_mode {other:?}: expected auto, standard, performance, or yolo"
        )),
    }
}

/// Read the parameters of a spoken-language request.
fn parse_spoken_language_request(x: &Value) -> Result<SpokenLanguageRequest, String> {
    const CTX: &str = "spoken_language";
    let mut sources: Vec<String> = Vec::new();
    if let Some(path) = optional_str(x, "source")? {
        refuse_parent_dir_segments(path, "source")?;
        sources.push(path.to_owned());
    }
    if let Some(list) = x.get("sources").and_then(Value::as_array) {
        for entry in list {
            let path = entry
                .as_str()
                .filter(|value| !value.trim().is_empty())
                .ok_or("sources must name each source file as a path")?;
            refuse_parent_dir_segments(path, "sources")?;
            sources.push(path.to_owned());
        }
    }
    let minimum_confidence = number(
        x,
        "minimum_confidence",
        disc_library::spoken_language::default_minimum_confidence(),
    )?;
    if !(0.0..=1.0).contains(&minimum_confidence) {
        return Err("Invalid minimum_confidence: must be between zero and one".into());
    }
    let analysis_seconds = number(x, "analysis_seconds", 60.0)?;
    if analysis_seconds < 0.0 {
        return Err("Invalid analysis_seconds: must not be negative".into());
    }
    let window_seconds = number(
        x,
        "window_seconds",
        disc_library::spoken_language::WINDOW_SECONDS,
    )?;
    if !window_seconds.is_finite() || window_seconds <= 0.0 {
        return Err("Invalid window_seconds: must be positive".into());
    }
    let window_hop_seconds = number(
        x,
        "window_hop_seconds",
        disc_library::spoken_language::WINDOW_HOP_SECONDS,
    )?;
    if !window_hop_seconds.is_finite() || window_hop_seconds <= 0.0 {
        return Err("Invalid window_hop_seconds: must be positive".into());
    }
    let min_speech_seconds = number(
        x,
        "min_speech_seconds",
        disc_library::spoken_language::MIN_SPEECH_SECONDS,
    )?;
    if !min_speech_seconds.is_finite() || min_speech_seconds <= 0.0 {
        return Err("Invalid min_speech_seconds: must be positive".into());
    }
    let min_speech_share = number(
        x,
        "min_speech_share",
        disc_library::spoken_language::MIN_SPEECH_SHARE,
    )?;
    if !min_speech_share.is_finite() || !(0.0..=1.0).contains(&min_speech_share) {
        return Err("Invalid min_speech_share: must be between zero and one".into());
    }
    let workers = optional_usize(x, "workers", CTX)?.unwrap_or(0);
    let resource_mode = match optional_str(x, "resource_mode")? {
        Some(raw) => parse_spoken_resource_mode(raw)?,
        None => None,
    };
    let policy_name = optional_str(x, "mismatch_policy")?
        .unwrap_or(disc_library::spoken_language::selection::DEFAULT_MISMATCH_POLICY)
        .to_owned();
    let policy = disc_library::spoken_language::selection::policy_from_name(&policy_name)?;
    let preferred: Vec<String> = optional_str(x, "preferred_languages")?
        .unwrap_or("")
        .split([',', ';', ' '])
        .map(str::trim)
        .filter(|code| !code.is_empty())
        .map(|code| disc_library::spoken_language::selection::normalize_code(code))
        .filter(|code| !code.is_empty())
        .collect();
    let report = optional_str(x, "report")?.map(str::to_owned);
    if let Some(path) = report.as_deref() {
        refuse_parent_dir_segments(path, "report")?;
    }
    Ok(SpokenLanguageRequest {
        sources,
        track: optional_usize(x, "track", CTX)?,
        minimum_confidence,
        analysis_seconds,
        window_seconds,
        window_hop_seconds,
        min_speech_seconds,
        min_speech_share,
        workers,
        resource_mode,
        preferred,
        policy,
        policy_name,
        report,
    })
}

/// Validate one published field of the spoken-language family.
pub(crate) fn validate_spoken_language_field(field: &str, value: &Value) -> Result<(), String> {
    match field {
        "check" => {
            if value.as_bool().is_none() {
                return Err("Invalid check: must be true or false".into());
            }
            Ok(())
        }
        "minimum_confidence" => {
            let number = value
                .as_f64()
                .ok_or("minimum_confidence must be a number")?;
            if !(0.0..=1.0).contains(&number) {
                return Err("Invalid minimum_confidence: must be between zero and one".into());
            }
            Ok(())
        }
        "analysis_seconds" => {
            let number = value.as_f64().ok_or("analysis_seconds must be a number")?;
            if !number.is_finite() || number < 0.0 {
                return Err("Invalid analysis_seconds: must not be negative".into());
            }
            Ok(())
        }
        "window_seconds" => {
            let number = value.as_f64().ok_or("window_seconds must be a number")?;
            if !number.is_finite() || number <= 0.0 {
                return Err("Invalid window_seconds: must be positive".into());
            }
            Ok(())
        }
        "window_hop_seconds" => {
            let number = value
                .as_f64()
                .ok_or("window_hop_seconds must be a number")?;
            if !number.is_finite() || number <= 0.0 {
                return Err("Invalid window_hop_seconds: must be positive".into());
            }
            Ok(())
        }
        "min_speech_seconds" => {
            let number = value
                .as_f64()
                .ok_or("min_speech_seconds must be a number")?;
            if !number.is_finite() || number <= 0.0 {
                return Err("Invalid min_speech_seconds: must be positive".into());
            }
            Ok(())
        }
        "min_speech_share" => {
            let number = value.as_f64().ok_or("min_speech_share must be a number")?;
            if !number.is_finite() || !(0.0..=1.0).contains(&number) {
                return Err("Invalid min_speech_share: must be between zero and one".into());
            }
            Ok(())
        }
        "workers" => {
            if value.as_u64().is_none() {
                return Err("Invalid workers: must be a non-negative integer".into());
            }
            Ok(())
        }
        "resource_mode" => {
            let raw = value
                .as_str()
                .ok_or("resource_mode must be a mode name")?;
            parse_spoken_resource_mode(raw).map(|_| ())
        }
        "mismatch_policy" => {
            let raw = value.as_str().ok_or("mismatch_policy must be a name")?;
            disc_library::spoken_language::selection::policy_from_name(raw).map(|_| ())
        }
        other => Err(format!("Unknown spoken_language field {other:?}")),
    }
}

/// Analyze one decoded source file, fanning independent audio tracks across
/// available CPU workers and assembling track results in deterministic order.
fn analyze_spoken_source(
    source_path: &str,
    request: &SpokenLanguageRequest,
    source_workers: usize,
) -> Result<Value, String> {
    use disc_library::spoken_language as spoken;
    let (program, _) = read_media_container_order(Path::new(source_path))?;
    if program.audio.is_empty() {
        return Err(format!("The source {source_path} carries no audio track"));
    }
    if let Some(wanted) = request.track {
        if wanted >= program.audio.len() {
            return Err(format!(
                "The source {source_path} carries {} audio tracks, so track {wanted} is not one of them",
                program.audio.len()
            ));
        }
    }

    let selected_indices: Vec<usize> = (0..program.audio.len())
        .filter(|index| request.track.map_or(true, |wanted| wanted == *index))
        .collect();

    let track_worker_threads = source_workers.max(1).min(selected_indices.len().max(1));
    let inner_workers = (source_workers / track_worker_threads).max(1);

    let analyze_one_track = |index: usize| -> (spoken::TrackLanguage, Value) {
        let track = &program.audio[index];
        let channels = track.channels.max(1) as usize;
        let window = if request.analysis_seconds > 0.0 {
            let frames = (request.analysis_seconds * track.sample_rate as f64) as usize;
            let samples = frames.saturating_mul(channels);
            &track.samples[..samples.min(track.samples.len())]
        } else {
            &track.samples[..]
        };
        let config = spoken::AnalysisConfig {
            minimum_confidence: request.minimum_confidence,
            window_seconds: request.window_seconds,
            window_hop_seconds: request.window_hop_seconds,
            min_speech_seconds: request.min_speech_seconds,
            min_speech_share: request.min_speech_share,
            workers: inner_workers,
            resource_mode: request.resource_mode,
        };
        let report =
            spoken::analyze_samples_with_config(window, channels, track.sample_rate, config);
        let declared = String::from_utf8_lossy(&track.language).trim().to_owned();
        let reading = spoken::TrackLanguage {
            track: index,
            declared: declared.clone(),
            detected: report.language,
            confidence: report.confidence,
            uncertain: report.uncertain,
        };
        let entry = json!({
            "track": index,
            "declared": declared,
            "detected": report.language,
            "language_name": report.language_name,
            "confidence": report.confidence,
            "uncertain": report.uncertain,
            "supported_language": report.supported_language,
            "in_set_score": report.in_set_score,
            "reason": report.reason,
            "speech_seconds": report.speech_seconds,
            "music_seconds": report.music_seconds,
            "silence_seconds": report.silence_seconds,
            "analyzed_seconds": report.analyzed_seconds,
            "syllables": report.syllables,
            "candidates": report.candidates,
            "segments": report.segments,
        });
        (reading, entry)
    };

    let pairs: Vec<(spoken::TrackLanguage, Value)> = if track_worker_threads <= 1 {
        selected_indices.into_iter().map(analyze_one_track).collect()
    } else {
        let chunk_size = selected_indices.len().div_ceil(track_worker_threads);
        let batches: Vec<Vec<(spoken::TrackLanguage, Value)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(track_worker_threads);
            for chunk in selected_indices.chunks(chunk_size) {
                let analyze = &analyze_one_track;
                handles.push(scope.spawn(move || {
                    chunk.iter().map(|&idx| analyze(idx)).collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("spoken-language track worker panicked"))
                .collect()
        });
        batches.into_iter().flatten().collect()
    };

    let mut readings = Vec::with_capacity(pairs.len());
    let mut tracks = Vec::with_capacity(pairs.len());
    for (reading, entry) in pairs {
        readings.push(reading);
        tracks.push(entry);
    }

    let choice = spoken::selection::choose_track(
        &readings,
        &request.preferred,
        request.policy,
        request.minimum_confidence,
    );
    Ok(json!({
        "source": source_path,
        "tracks": tracks,
        "leading_track": choice.leading,
        "matches_preference": choice.matches_preference,
        "may_truncate": choice.may_truncate,
        "mismatched_tracks": choice.mismatched,
        "order": choice.order,
        "reason": choice.reason,
    }))
}

/// The spoken-language reading: identify the language of each audio track from
/// the audio itself across CPU cores, report the confidence behind that answer
/// and the stretches of the source that carry it, and name the tracks whose
/// spoken language disagrees with the tag the container gives them.
fn spoken_language_operation(x: &Value) -> Result<Value, String> {
    use disc_library::spoken_language as spoken;
    let request = parse_spoken_language_request(x)?;
    if request.sources.is_empty() {
        return Err("Name a source file, or a list of source files, to read".into());
    }
    let effective_workers = spoken::resolve_workers(request.workers, request.resource_mode);
    let source_threads = effective_workers.max(1).min(request.sources.len());
    let per_source_workers = (effective_workers / source_threads).max(1);

    let sources: Vec<Value> = if source_threads <= 1 {
        let mut out = Vec::with_capacity(request.sources.len());
        for source_path in &request.sources {
            out.push(analyze_spoken_source(
                source_path,
                &request,
                effective_workers,
            )?);
        }
        out
    } else {
        let chunk_size = request.sources.len().div_ceil(source_threads);
        let batches: Vec<Vec<Result<Value, String>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(source_threads);
            for chunk in request.sources.chunks(chunk_size) {
                let req_ref = &request;
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|path| analyze_spoken_source(path, req_ref, per_source_workers))
                        .collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("spoken-language source worker panicked"))
                .collect()
        });
        let mut out = Vec::with_capacity(request.sources.len());
        for batch in batches {
            for res in batch {
                out.push(res?);
            }
        }
        out
    };

    let document = json!({
        "detector": spoken::DETECTOR,
        "supported_languages": spoken::supported_languages().len(),
        "mismatch_policy": request.policy_name,
        "preferred_languages": request.preferred,
        "minimum_confidence": request.minimum_confidence,
        "analysis_seconds": request.analysis_seconds,
        "window_seconds": request.window_seconds,
        "window_hop_seconds": request.window_hop_seconds,
        "min_speech_seconds": request.min_speech_seconds,
        "min_speech_share": request.min_speech_share,
        "workers": effective_workers,
        "sources": sources,
    });
    if let Some(path) = request.report.as_deref() {
        write_spoken_language_report(Path::new(path), &document)?;
    }
    Ok(document)
}

/// Write the spoken-language report as one JSON document.
fn write_spoken_language_report(path: &Path, document: &Value) -> Result<(), String> {
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "the report must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the report directory: {error}"))?;
        }
    }
    let bytes =
        serde_json::to_vec_pretty(document).map_err(|error| format!("Cannot write the report: {error}"))?;
    std::fs::write(path, bytes).map_err(|error| format!("Cannot write the report: {error}"))?;
    Ok(())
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
                ..Default::default()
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
        let topology = active_topology(crate::overrides::accelerators_enabled());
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
                            ..Default::default()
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

/// Broadcast sidechain ducking and per-source routing over real files. The
/// `duck` action lowers every `ducked` source by the summed `key` sources
/// with the validated threshold, ratio, amount, attack, release and hold
/// controls, then routes every source to the configured recording output
/// tracks (default 6, runtime-configurable via `max_output_tracks`) and to
/// the monitoring bus. The `route` action performs the same
/// routing without ducking. The `status` action answers with the effective
/// controls and needs no files at all. No sample is ever dropped: a source
/// shorter than the program keeps its frames on its own track.
pub fn audio_ducking_operation(x: &Value) -> Result<Value, String> {
    let action = optional_str(x, "action")?.unwrap_or("status");
    match action {
        "status" => {
            let settings = disc_library::audio_ducking::DuckSettings::from_values(x)?;
            Ok(disc_library::audio_ducking::status_report(&settings))
        }
        "duck" | "route" => audio_ducking_files(x, action == "duck"),
        other => Err(format!(
            "Invalid audio_ducking action {other:?}: expected duck, route or status"
        )),
    }
}

#[derive(Clone)]
struct DuckingSource {
    path: String,
    role: disc_library::audio_ducking::Role,
    track: Option<usize>,
    monitor: bool,
    gain_db: f64,
    mute: bool,
    audio_track: Option<usize>,
}

fn parse_ducking_sources(x: &Value, max_output_tracks: usize) -> Result<Vec<DuckingSource>, String> {
    use disc_library::audio_ducking::GAIN_MAX_DB;
    let items = match x.get("sources") {
        None => return Err("audio_ducking needs a sources list".into()),
        Some(Value::Array(items)) if items.is_empty() => {
            return Err("audio_ducking needs a non-empty sources list".into())
        }
        Some(Value::Array(items)) => items.clone(),
        Some(_) => return Err("Invalid audio_ducking sources: expected an array".into()),
    };
    let known = [
        "source",
        "role",
        "track",
        "monitor",
        "gain_db",
        "mute",
        "audio_track",
    ];
    let mut sources = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| format!("Invalid audio_ducking sources[{index}]: expected an object"))?;
        for key in object.keys() {
            if !known.contains(&key.as_str()) {
                return Err(format!(
                    "Invalid audio_ducking sources[{index}]: unknown field {key:?}"
                ));
            }
        }
        let path = field(item, "source")?.to_owned();
        let role = match optional_str(item, "role")? {
            Some(raw) => disc_library::audio_ducking::Role::parse(raw)?,
            None => disc_library::audio_ducking::Role::Ducked,
        };
        let track = optional_usize(item, "track", &format!("audio_ducking sources[{index}]"))?;
        if let Some(track) = track {
            if track < 1 || track > max_output_tracks {
                return Err(format!(
                    "Invalid audio_ducking sources[{index}] track {track}: must be 1..={max_output_tracks}"
                ));
            }
        }
        let gain_db = optional_f64(
            item,
            "gain_db",
            0.0,
            &format!("audio_ducking sources[{index}]"),
        )?;
        if !gain_db.is_finite() || gain_db.abs() > GAIN_MAX_DB {
            return Err(format!(
                "Invalid audio_ducking sources[{index}] gain_db {gain_db}: must be within +-{GAIN_MAX_DB} dB"
            ));
        }
        sources.push(DuckingSource {
            path,
            role,
            track,
            monitor: optional_bool(item, "monitor", false)?,
            gain_db,
            mute: optional_bool(item, "mute", false)?,
            audio_track: optional_usize(
                item,
                "audio_track",
                &format!("audio_ducking sources[{index}]"),
            )?,
        });
    }
    Ok(sources)
}

fn audio_ducking_files(x: &Value, duck: bool) -> Result<Value, String> {
    use disc_library::audio_ducking::{
        route_and_duck, DuckSettings, SourceInput, SourceRoute,
    };
    let settings = DuckSettings::from_values(x)?;
    let output = field(x, "output")?.to_owned();
    let tracks_dir = optional_str(x, "tracks_dir")?;
    let monitor_out = optional_str(x, "monitor")?;
    let format = optional_str(x, "format")?;
    let bitrate = bitrate_from_input(x)?;

    let parsed = parse_ducking_sources(x, settings.max_output_tracks)?;
    let source_paths: Vec<&str> = parsed.iter().map(|source| source.path.as_str()).collect();
    validate_new_output_path(&output, &source_paths)?;
    if let Some(dir) = tracks_dir {
        refuse_parent_dir_segments(dir, "tracks_dir")?;
        if normalize_collision_path(Path::new(dir)) == normalize_collision_path(Path::new(&output))
        {
            return Err(
                "Invalid audio_ducking tracks_dir: must differ from the program output".into()
            );
        }
    }
    let norm_output = normalize_collision_path(Path::new(&output));
    if let Some(monitor) = monitor_out {
        refuse_parent_dir_segments(monitor, "monitor")?;
        validate_new_output_path(monitor, &source_paths)?;
        if normalize_collision_path(Path::new(monitor)) == norm_output {
            return Err(
                "Invalid audio_ducking monitor: must differ from the program output".into()
            );
        }
    }

    // Read every source, then conform mixed sample rates and channel counts in
    // parallel to the highest rate and channel width present so no source loses
    // bandwidth or spatial layout before sidechain detection and routing.
    let mut loaded: Vec<(DuckingSource, Soundtrack)> = Vec::with_capacity(parsed.len());
    for (index, source) in parsed.iter().enumerate() {
        let program = read_media(Path::new(&source.path))
            .map_err(|e| format!("sources[{index}]: {e}"))?;
        let audio_tracks = program.audio;
        if audio_tracks.is_empty() {
            return Err(format!("sources[{index}] has no audio"));
        }
        let track = match source.audio_track {
            Some(idx) if idx < audio_tracks.len() => audio_tracks[idx].clone(),
            Some(idx) => {
                return Err(format!("sources[{index}] does not have audio track {idx}"))
            }
            None => audio_tracks.into_iter().next().unwrap(),
        };
        if track.frames() == 0 || track.samples.iter().any(|value| !value.is_finite()) {
            return Err(format!("sources[{index}] is empty or nonfinite"));
        }
        loaded.push((source.clone(), track));
    }
    let sample_rate = loaded
        .iter()
        .map(|(_, track)| track.sample_rate)
        .max()
        .unwrap_or(48_000);
    let channels = loaded
        .iter()
        .map(|(_, track)| track.channels)
        .max()
        .unwrap_or(1);
    let source_shapes: Vec<(u32, usize)> = loaded
        .iter()
        .map(|(_, track)| (track.sample_rate, track.channels))
        .collect();

    let topology = active_topology(crate::overrides::accelerators_enabled());
    let needs_conform = source_shapes
        .iter()
        .any(|&(rate, ch)| rate != sample_rate || ch != channels);
    let (conformed_tracks, conform_receipt) = if needs_conform {
        let (results, receipt) = parallel_map(
            &topology,
            "audio_ducking_conform",
            &loaded,
            |(_, track)| -> Result<Soundtrack, String> {
                let samples = disc_library::audio_ducking::conform_source(
                    &track.samples,
                    track.sample_rate,
                    track.channels,
                    sample_rate,
                    channels,
                )?;
                if samples.iter().any(|v| !v.is_finite()) {
                    return Err("Conformed audio contains nonfinite samples".into());
                }
                Ok(Soundtrack::new(sample_rate, channels, samples))
            },
        );
        let mut tracks = Vec::with_capacity(results.len());
        for (index, item) in results.into_iter().enumerate() {
            tracks.push(item.map_err(|e| format!("sources[{index}]: {e}"))?);
        }
        (tracks, Some(receipt))
    } else {
        (loaded.iter().map(|(_, track)| track.clone()).collect(), None)
    };

    // Sources without an explicit track are assigned in order across the
    // configured recording tracks; explicit tracks may share a track, which sums them.
    let mut next_auto = 1usize;
    let mut routes: Vec<SourceRoute> = Vec::with_capacity(parsed.len());
    for (index, source) in parsed.iter().enumerate() {
        let track = match source.track {
            Some(track) => track,
            None => {
                let track = next_auto;
                next_auto = if next_auto >= settings.max_output_tracks {
                    1
                } else {
                    next_auto + 1
                };
                track
            }
        };
        routes.push(SourceRoute {
            source: index,
            track,
            monitor: source.monitor,
            gain_db: source.gain_db,
            mute: source.mute,
        });
    }

    let inputs: Vec<SourceInput> = loaded
        .iter()
        .zip(conformed_tracks.iter())
        .map(|((source, _), track)| SourceInput {
            samples: &track.samples,
            role: source.role,
            label: source.path.clone(),
        })
        .collect();
    let routed = route_and_duck(&inputs, &routes, &settings, sample_rate, channels, duck)
        .map_err(|e| format!("sources: {e}"))?;

    // Measure every output track in parallel once (true peak and ITU BS.1770
    // integrated loudness) and reuse those measurements for stems and report.
    let track_positions: Vec<usize> = (0..routed.tracks.len()).collect();
    let (measured_results, measure_receipt) = parallel_map(
        &topology,
        "audio_ducking_measure_tracks",
        &track_positions,
        |&position| -> Result<(f64, Option<f64>), String> {
            let samples = &routed.track_samples[position];
            let peak = crate::studio_audio_mixer::true_peak(
                &crate::studio_audio_mixer::Block::new(channels, samples.clone())
                    .map_err(|e| e.to_string())?,
            );
            let peak_db = if peak > 0.0 {
                20.0 * peak.log10()
            } else {
                -120.0
            };
            let loudness = crate::audio_mastering::measure(&Soundtrack::new(
                sample_rate,
                channels,
                samples.clone(),
            ));
            Ok((peak_db, loudness.integrated))
        },
    );
    let mut track_metrics: Vec<(f64, Option<f64>)> = Vec::with_capacity(measured_results.len());
    for item in measured_results {
        track_metrics.push(item?);
    }

    // Write the program first so a failure never leaves stems behind without
    // the mix they belong to; the stems and the monitor mix clean up after it.
    let program_samples = routed.program();
    let program_finite = program_samples.iter().all(|v| v.is_finite());
    let program_sound = Soundtrack::new(sample_rate, channels, program_samples);
    let out_format = AudioFormat::resolve_output(Path::new(&output), format)?;
    let out_bitrate = bitrate.unwrap_or(0);
    let receipt = write_media(
        &norm_output,
        &MediaProgram::audio_only(vec![program_sound]),
        Some(out_format.extension()),
        out_bitrate,
    )?;

    let mut written: Vec<std::path::PathBuf> = vec![norm_output.clone()];
    let result = (|| -> Result<Value, String> {
        let mut stems: Vec<Value> = Vec::new();
        if let Some(dir) = tracks_dir {
            let dir_path = normalize_collision_path(Path::new(dir));
            std::fs::create_dir_all(&dir_path)
                .map_err(|e| format!("Cannot create tracks directory {dir}: {e}"))?;
            for (position, plan) in routed.tracks.iter().enumerate() {
                let stem_path = dir_path.join(format!("track_{:02}.wav", plan.track));
                if stem_path.exists() || stem_path.symlink_metadata().is_ok() {
                    return Err(format!(
                        "Stem output '{}' already exists; stem paths must be new files",
                        stem_path.display()
                    ));
                }
                let stem = Soundtrack::new(
                    sample_rate,
                    channels,
                    routed.track_samples[position].clone(),
                );
                let (_, integrated_lufs) = track_metrics[position];
                write_media(&stem_path, &MediaProgram::audio_only(vec![stem]), Some("wav"), 0)?;
                stems.push(json!({
                    "track": plan.track,
                    "output": stem_path.display().to_string(),
                    "format": "wav",
                    "sources": plan.sources,
                    "frames": routed.frames,
                    "channels": channels,
                    "loudness_lufs": integrated_lufs,
                }));
                written.push(stem_path);
            }
        }
        let monitor = match monitor_out {
            Some(monitor) => {
                let monitor_path = normalize_collision_path(Path::new(monitor));
                if monitor_path.exists() || monitor_path.symlink_metadata().is_ok() {
                    return Err(format!(
                        "Monitor output '{}' already exists; monitor paths must be new files",
                        monitor_path.display()
                    ));
                }
                let monitor_sound =
                    Soundtrack::new(sample_rate, channels, routed.monitor.clone());
                write_media(
                    &monitor_path,
                    &MediaProgram::audio_only(vec![monitor_sound]),
                    Some("wav"),
                    0,
                )?;
                written.push(monitor_path.clone());
                json!({
                    "written": true,
                    "path": monitor_path.display().to_string(),
                    "format": "wav",
                    "frames": routed.frames,
                })
            }
            None => json!({"written": false}),
        };

        let mut tracks: Vec<Value> = Vec::with_capacity(routed.tracks.len());
        for (position, plan) in routed.tracks.iter().enumerate() {
            let (peak_db, integrated_lufs) = track_metrics[position];
            let ducked_frames = plan
                .sources
                .iter()
                .filter_map(|index| routed.stats.get(*index))
                .map(|stat| stat.ducked_frames)
                .max()
                .unwrap_or(0);
            let max_reduction_db = plan
                .sources
                .iter()
                .filter_map(|index| routed.stats.get(*index))
                .map(|stat| stat.max_reduction_db)
                .fold(0.0_f64, f64::max);
            tracks.push(json!({
                "track": plan.track,
                "sources": plan.sources,
                "frames": routed.frames,
                "peak_db": (peak_db * 10.0).round() / 10.0,
                "loudness_lufs": integrated_lufs,
                "ducked_frames": ducked_frames,
                "max_reduction_db": (max_reduction_db * 10.0).round() / 10.0,
            }));
        }
        let sources: Vec<Value> = routed
            .stats
            .iter()
            .enumerate()
            .map(|(index, stat)| {
                let (orig_rate, orig_channels) = source_shapes[index];
                json!({
                    "index": stat.index,
                    "path": stat.label,
                    "role": stat.role,
                    "track": stat.track,
                    "frames": stat.frames,
                    "original_sample_rate": orig_rate,
                    "original_channels": orig_channels,
                    "resampled": orig_rate != sample_rate,
                    "remixed": orig_channels != channels,
                    "gain_db": stat.gain_db,
                    "muted": stat.muted,
                    "ducked_frames": stat.ducked_frames,
                    "max_reduction_db": (stat.max_reduction_db * 10.0).round() / 10.0,
                })
            })
            .collect();
        let output_written_bytes = std::fs::metadata(&norm_output).map(|m| m.len()).unwrap_or(0);
        let preserved = program_finite
            && output_written_bytes > 0
            && routed.frames > 0
            && routed.stats.iter().all(|stat| stat.frames <= routed.frames)
            && routed.tracks.iter().map(|plan| plan.sources.len()).sum::<usize>()
                == routed.stats.len();
        let compute_threads = conform_receipt
            .as_ref()
            .map_or(measure_receipt.threads, |r| r.threads.max(measure_receipt.threads));
        Ok(json!({
            "operation": "audio_ducking",
            "action": if duck { "duck" } else { "route" },
            "max_output_tracks": settings.max_output_tracks,
            "output": norm_output.display().to_string(),
            "format": receipt.format.extension(),
            "channels": channels,
            "sample_rate": sample_rate,
            "frames": routed.frames,
            "duration_ms": ((routed.frames as f64 / sample_rate as f64) * 1000.0).round() as u64,
            "audio_preserved": preserved,
            "compute": {
                "engine": measure_receipt.engine,
                "threads": compute_threads,
                "fallback_used": measure_receipt.fallback_used,
            },
            "ducking": {
                "applied": duck,
                "threshold_db": settings.threshold_db,
                "ratio": settings.ratio,
                "amount_db": settings.amount_db,
                "attack_ms": settings.attack_ms,
                "release_ms": settings.release_ms,
                "hold_ms": settings.hold_ms,
            },
            "sources": sources,
            "tracks": tracks,
            "monitor": monitor,
            "stems": stems,
        }))
    })();
    match result {
        Ok(report) => Ok(report),
        Err(err) => {
            for path in &written {
                let _ = std::fs::remove_file(path);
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

/// Frame interpolation writes the target rate with the shared motion engine.
/// The engine keeps the source timing, so the pictures carry the audio with
/// them. The receipt keeps the media-operation shape; the frames the
/// operator gained travel with the execution telemetry.
fn frame_interpolation_operation(x: &Value) -> Result<Value, String> {
    let fields = x.as_object().ok_or("Expected a JSON object")?;
    let planned = crate::frame_interpolation::plan_request(fields)?;
    let source = planned
        .get("source")
        .and_then(Value::as_str)
        .ok_or("Missing source")?
        .to_owned();
    let threshold = crate::frame_interpolation::scene_cut_threshold(fields);
    let workers = crate::frame_interpolation::requested_workers(fields);
    let mut result = remap::execute_video(&Value::Object(planned))?;
    let header = crate::footage::probe_precision_header(Path::new(&source))?;
    if let Some(map) = result.as_object_mut() {
        let output_frames = map.get("video_frames").and_then(Value::as_u64).unwrap_or(0);
        let source_frames = header.frame_count as u64;
        let timing = map
            .get("execution")
            .and_then(|execution| execution.get("timing"));
        let target_fps_num = timing
            .and_then(|timing| timing.get("nominal_fps_num"))
            .cloned()
            .unwrap_or(Value::Null);
        let target_fps_den = timing
            .and_then(|timing| timing.get("nominal_fps_den"))
            .cloned()
            .unwrap_or(Value::Null);
        let detail = json!({
            "method": "bidirectional_motion",
            "source_frames": source_frames,
            "generated_frames": output_frames.saturating_sub(source_frames),
            "scene_cut_threshold": threshold,
            "requested_workers": workers,
            "target_fps_num": target_fps_num,
            "target_fps_den": target_fps_den,
        });
        if let Some(execution) = map.get_mut("execution").and_then(Value::as_object_mut) {
            execution.insert("frame_interpolation".into(), detail);
        }
    }
    Ok(result)
}

fn media_operation(name: &str, x: &Value) -> Result<Value, String> {
    use crate::footage::Clip;
    let mut sources = Vec::new();
    if name == "time_remap" {
        return remap::execute_video(x);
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
            crate::engine_cli::sync_memory_budget_settings()?;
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
                let channels = match x.get("output_channels") {
                    None | Some(Value::Null) => loaded
                        .iter()
                        .filter(|(_, idx, _)| *idx == track_index)
                        .map(|(_, _, sound)| sound.channels)
                        .max()
                        .unwrap_or(reference.channels),
                    Some(v) => v
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .ok_or("output_channels must be a positive integer")?,
                };
                let mut frames = 0usize;
                for (spec, index, sound) in &loaded {
                    if *index != track_index {
                        continue;
                    }
                    if sound.sample_rate != rate {
                        return Err("Mixer tracks require matching sample rates".into());
                    }
                    let offset = number(spec, "offset_seconds", 0.0)?;
                    if offset < 0.0 {
                        return Err("offset_seconds must be nonnegative".into());
                    }
                    let sync_ms = number(spec, "sync_offset_ms", 0.0)?;
                    let total_shift_frames = (offset * rate as f64 + sync_ms * 0.001 * rate as f64).round();
                    if !total_shift_frames.is_finite() || total_shift_frames.abs() > isize::MAX as f64 {
                        return Err("Track offset overflow".into());
                    }
                    let end_frames = if total_shift_frames >= 0.0 {
                        (total_shift_frames as usize)
                            .checked_add(sound.frames())
                            .ok_or("Mix duration overflow")?
                    } else {
                        let advance = (-total_shift_frames) as usize;
                        sound.frames().saturating_sub(advance)
                    };
                    frames = frames.max(end_frames.max(sound.frames()));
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
                    let gain = 10_f64.powf(gain_db / 20.0);
                    let pan = parse_mixer_balance(spec)?;
                    let pan_law = parse_mixer_pan_law(spec)?;
                    let mono_downmix = parse_optional_bool(spec, "mono_downmix", false)?;
                    let (left, right) = if sound.channels == 1 && pan_law == PanLaw::Balance {
                        pan_gains(pan, PanLaw::ConstantPower)
                    } else {
                        pan_gains(pan, pan_law)
                    };
                    let offset = number(spec, "offset_seconds", 0.0)?;
                    let sync_ms = number(spec, "sync_offset_ms", 0.0)?;
                    let shift_frames =
                        (offset * rate as f64 + sync_ms * 0.001 * rate as f64).round() as isize;
                    let in_ch = sound.channels;
                    let mut frame_f64 = vec![0.0f64; in_ch];
                    for src_frame in 0..sound.frames() {
                        let dst_frame = src_frame as isize + shift_frames;
                        if dst_frame < 0 || dst_frame as usize >= frames {
                            continue;
                        }
                        let dst_base = dst_frame as usize * channels;
                        for c in 0..in_ch {
                            frame_f64[c] = f64::from(sound.samples[src_frame * in_ch + c]);
                        }
                        if mono_downmix || channels == 1 {
                            let mono = downmix_frame_to_mono(&frame_f64);
                            if channels == 1 {
                                samples[dst_base] += (mono * gain) as f32;
                            } else {
                                samples[dst_base] += (mono * gain * left) as f32;
                                samples[dst_base + 1] += (mono * gain * right) as f32;
                            }
                        } else if in_ch == 1 {
                            samples[dst_base] += (frame_f64[0] * gain * left) as f32;
                            samples[dst_base + 1] += (frame_f64[0] * gain * right) as f32;
                        } else if in_ch == channels {
                            for c in 0..channels {
                                let side_g = match channel_side(c, in_ch) {
                                    ChannelSide::Left => left,
                                    ChannelSide::Right => right,
                                    ChannelSide::Center => 1.0,
                                };
                                samples[dst_base + c] += (frame_f64[c] * gain * side_g) as f32;
                            }
                        } else if channels == 2 {
                            const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
                            let mut l = frame_f64[0];
                            let mut r = frame_f64[1];
                            if in_ch >= 5 {
                                let c = frame_f64[2] * INV_SQRT_2;
                                l += c;
                                r += c;
                            }
                            if in_ch == 4 {
                                l += frame_f64[2] * INV_SQRT_2;
                                r += frame_f64[3] * INV_SQRT_2;
                            } else if in_ch == 5 {
                                l += frame_f64[3] * INV_SQRT_2;
                                r += frame_f64[4] * INV_SQRT_2;
                            } else if in_ch == 6 {
                                l += frame_f64[4] * INV_SQRT_2;
                                r += frame_f64[5] * INV_SQRT_2;
                            } else if in_ch >= 8 {
                                l += 0.5 * (frame_f64[4] + frame_f64[6]);
                                r += 0.5 * (frame_f64[5] + frame_f64[7]);
                            }
                            samples[dst_base] += (l * gain * left) as f32;
                            samples[dst_base + 1] += (r * gain * right) as f32;
                        } else {
                            for c in 0..in_ch.min(channels) {
                                let side_g = match channel_side(c, in_ch) {
                                    ChannelSide::Left => left,
                                    ChannelSide::Right => right,
                                    ChannelSide::Center => 1.0,
                                };
                                samples[dst_base + c] += (frame_f64[c] * gain * side_g) as f32;
                            }
                        }
                    }
                }
                let mut soundtrack = loaded
                    .iter()
                    .find(|(_, index, _)| *index == track_index)
                    .ok_or("Missing mixer track")?
                    .2
                    .clone();
                soundtrack.channels = channels;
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
mod spoken_language_probe {
    use super::*;

    /// Every fixture is read from its own audio.
    ///
    /// The readings are printed so a change in the models can be seen at a
    /// glance, and the properties that must hold whatever the models say
    /// are asserted: silence and music are given no language, and speech
    /// is given one.
    #[test]
    fn every_fixture_is_read_from_its_own_audio() {
        let dir = std::path::Path::new("tests/fixtures/spoken_language");
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|name| name.ends_with(".mp3"))
            .collect();
        names.sort();
        assert!(!names.is_empty(), "the fixtures are there");
        for name in names {
            let (program, _) = read_media_container_order(&dir.join(&name)).unwrap();
            let track = &program.audio[0];
            let channels = track.channels.max(1) as usize;
            let report = disc_library::spoken_language::analyze_samples(
                &track.samples,
                channels,
                track.sample_rate,
                disc_library::spoken_language::default_minimum_confidence(),
            );
            let candidates: Vec<String> = report
                .candidates
                .iter()
                .map(|entry| format!("{}:{:.3}", entry.language, entry.confidence))
                .collect();
            println!(
                "{name}: {} conf={:.4} uncertain={} reason={} syll={} speech={:.1} [{}]",
                report.language,
                report.confidence,
                report.uncertain,
                report.reason,
                report.syllables,
                report.speech_seconds,
                candidates.join(" ")
            );
            if name.starts_with("silence") || name.starts_with("instrumental") {
                assert_eq!(report.language, "und", "{name} carries no speech");
                assert!(report.uncertain, "{name} is not certain of anything");
                assert_eq!(report.reason, "not_enough_speech", "{name} holds no speech");
                continue;
            }
            if name.starts_with("swahili") {
                assert_eq!(report.language, "und", "{name} is outside the modeled catalog");
                assert!(report.uncertain, "{name} must be reported uncertain");
                assert!(!report.supported_language, "{name} must be marked unsupported");
                assert_eq!(
                    report.reason, "unsupported_language",
                    "{name} must report unsupported_language"
                );
                assert!(
                    report.candidates.len() >= 2,
                    "{name} still reports closest modeled candidates"
                );
                continue;
            }
            assert_ne!(report.language, "und", "{name} speaks a language");
            assert!(report.confidence > 0.0, "{name} holds some belief");
            assert!(
                ["identified", "close_candidates", "low_confidence"].contains(&report.reason),
                "{name} carries a known reason: {}",
                report.reason
            );
            assert!(
                report.candidates.len() >= 2,
                "{name} is measured against every known language"
            );
        }
    }
}
