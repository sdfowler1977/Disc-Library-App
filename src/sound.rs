//! File-backed studio audio operations. All processing uses the product's
//! pure-Rust audio/container decoders, encoders, and signal engines; inputs
//! and outputs support WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC,
//! OGG, Opus, MP4, MKV, MOV, and legacy media containers.
use crate::audio_io::{read_media, write_media, MediaProgram};
use crate::audio_mastering::{wave_bytes, Soundtrack, WaveFormat};
use crate::audio_waveform_editor::{
    build_flac, build_mp3, build_mp4, build_ogg_flac, choose_ringtone_window, cut_ringtone,
    is_mp3_xing_or_vbri_frame, kept_regions, measure, parse_mp3_frame, slice_mp3_frames,
    sound_regions, walk_mp3_frames, AacConfig, AudioBuffer, Mp3Cut, Mp3Frame, Mp4AudioTrack, Region,
    RingtoneSettings, SilenceSettings, WaveformEditor,
};
use crate::media_pipeline::aac::AacEncoder;
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::studio_audio_mixer::{
    Block, BusSettings, EqBand, EqKind, EqSettings, Mixer, Route, TrackSettings,
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    if name == "audio_waveform" {
        return audio_waveform_operation(x);
    }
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
    aac_bitrate_kbps: u32,
    format: String,
    output_folder: String,
}

/// The source the waveform editor works on.
///
/// A source the pipeline decodes is held as samples. An MPEG Layer III audio
/// source keeps its original frames for lossless stream edits.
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
        None => 192,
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
            n as u32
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
            if trimmed.is_empty() || s.chars().any(char::is_control) {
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
    use std::io::Read;
    // Probe only the signature before handing other formats to the media
    // reader. A movie should never be buffered here just to test for MP3.
    let mut header = [0; 4];
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.read_exact(&mut header).is_ok()
        && (matches!(&header, b"fLaC" | b"OggS") || &header[..3] == b"ID3"
            || (header[0] == 0xff && header[1] & 0xe6 == 0xe2))
    {
        let mut bytes = header.to_vec();
        file.read_to_end(&mut bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if crate::audio_waveform_editor::looks_like_flac(&bytes) {
            let decoded = crate::audio_waveform_editor::decode_flac(&bytes)?;
            if decoded.frames() == 0 {
                return Err("Empty FLAC audio track".into());
            }
            return Ok(WaveformMaterial::Decoded(decoded));
        }
        if waveform_is_mpeg_layer3(&bytes) {
            return Ok(WaveformMaterial::Mpeg(bytes));
        }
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
    }
    if let Some(parent) = destination.parent() {
        for folder in parent.ancestors().filter(|p| !p.as_os_str().is_empty()) {
            waveform_check_output_folder(folder)?;
        }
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

/// Keep the final name absent until the complete file is durable. Publication
/// must still refuse a competing writer that won after the path check.
fn publish_waveform(destination: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let part = destination.with_file_name(format!(".audio-{}.part", crate::queue::id()));
    let mut file = std::fs::File::create_new(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.map_err(|e| e.to_string())
        .and_then(|()| crate::queue::publish(&part, destination));
    if let Err(error) = result {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{}: {error}", destination.display()));
    }
    Ok(())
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
            publish_waveform(destination, &wave_bytes(&track, WaveFormat::Float32)?)?;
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
                        let bitrate = settings.aac_bitrate_kbps;
                        AudioFormat::M4a.validate_bitrate_kbps(bitrate, Some(channels), true)?;
                        let encoder = AacEncoder::new(buffer.sample_rate(), channels as u16, bitrate);
                        // Flush the final overlap block even when the input ends
                        // on an exact 1024-frame boundary.
                        let encoded = encoder.encode_pcm_f32(&buffer.to_f32(), 0);
                        Mp4AudioTrack::Aac {
                            frames: encoded.into_iter().map(|frame| frame.data).collect(),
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
            publish_waveform(destination, &build_mp4(&track)?)?;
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
            publish_waveform(destination, &build_flac(buffer)?)?;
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
            publish_waveform(destination, &build_ogg_flac(buffer)?)?;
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
            let encoded = build_mp3(buffer, settings.aac_bitrate_kbps)?;
            let held = walk_mp3_frames(&encoded)?;
            if held.is_empty() || !held.iter().all(|frame| frame.layer == 3) {
                return Err("MP3 encoder produced no valid MPEG Layer III frames".into());
            }
            publish_waveform(destination, &encoded)?;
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
    publish_waveform(destination, &cut.bytes)?;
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

/// Equal time bins cover every frame, including the last partial interval.
/// Take both extrema across channels so opposite phases cannot cancel out.
fn waveform_envelope(buffer: &AudioBuffer) -> Vec<[f64; 2]> {
    let frames = buffer.frames() as usize;
    let count = frames.min(512);
    let bins: Vec<_> = (0..count).collect();
    let scale = buffer.format().full_scale_units();
    parallel_map(&active_topology(false), "audio_waveform", &bins, |&index| {
        let start = index * frames / count * buffer.channels();
        let end = (index + 1) * frames / count * buffer.channels();
        let samples = &buffer.samples()[start..end];
        let (low, high) = samples.iter().fold((samples[0], samples[0]), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
        [low / scale, high / scale]
    }).0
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
                    result["waveform"] = json!(waveform_envelope(buffer));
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
            let buffer = waveform_decoded(&material)?;
            let silence = SilenceSettings {
                threshold_dbfs: settings.threshold_db,
                minimum_silence_ms: settings.min_silence_ms,
                keep_margin_ms: settings.keep_padding_ms,
            };
            let region = Region::new(0, buffer.frames())?;
            let sound = sound_regions(buffer, region, &silence)?;
            let kept = kept_regions(buffer, region, &silence)?;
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
