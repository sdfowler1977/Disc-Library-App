//! File-backed studio audio operations. All processing uses the product's WAV
//! decoder and signal engines; inputs and results are explicit media files.
use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use crate::studio_audio_mixer::{
    Block, BusSettings, CompressorSettings, DeEsserSettings, Destination, EqBand, EqKind,
    EqSettings, EqSlope, GateSettings, LimiterSettings, LoudnessReading, MixReport, Mixer,
    MixerTopology, Route, SidechainSettings, Tap, TrackSettings,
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
    let kind_str = x.get("kind").and_then(Value::as_str).unwrap_or("peaking");
    let kind = EqKind::parse(kind_str).ok_or("Unknown EQ kind")?;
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

fn parse_slope(value: &Value, key: &str) -> Result<EqSlope, String> {
    if let Some(n) = value.as_u64() {
        return EqSlope::from_db_per_octave(n)
            .ok_or_else(|| format!("Invalid {key}: expected 12, 24, or 48"));
    }
    if let Some(s) = value.as_str() {
        let trimmed = s.trim().to_ascii_lowercase();
        let trimmed = trimmed.strip_suffix("db").unwrap_or(&trimmed);
        if let Ok(n) = trimmed.parse::<u64>() {
            if let Some(slope) = EqSlope::from_db_per_octave(n) {
                return Ok(slope);
            }
        }
    }
    Err(format!("Invalid {key}: expected 12, 24, or 48"))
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

fn parse_buses(x: &Value, channels: usize) -> Result<Vec<BusSettings>, String> {
    let Some(value) = x.get("buses") else {
        return Ok(vec![BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            channels,
            gain_db: 0.0,
            mute: false,
            eq: None,
            compressor: None,
            limiter: None,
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
            _ => return Err("Unknown bus destination".into()),
        };
        let bus_channels = match map.get("channels") {
            None | Some(Value::Null) => channels,
            Some(value) => value
                .as_u64()
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| *count > 0)
                .ok_or("Invalid bus channels")?,
        };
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
        let compressor = match map.get("compressor") {
            None | Some(Value::Null) => None,
            Some(comp_val) => merge_compressor(comp_val, None)?,
        };
        let limiter = match map.get("limiter") {
            None | Some(Value::Null) => None,
            Some(lim_val) => merge_limiter(lim_val, None)?,
        };
        buses.push(BusSettings {
            name,
            destination,
            channels: bus_channels,
            gain_db,
            mute,
            eq,
            compressor,
            limiter,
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
    }
    if let Some(value) = spec.get("sidechain") {
        if value.is_null() || value == &Value::Bool(false) {
            if let Some(settings) = &mut compressor {
                settings.sidechain = None;
            }
        } else {
            let mut settings = compressor.unwrap_or_default();
            settings.sidechain = merge_sidechain(value, settings.sidechain)?;
            compressor = Some(settings);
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
        let mut settings = compressor.unwrap_or_default();
        settings.sidechain = merge_sidechain(&value, settings.sidechain)?;
        compressor = Some(settings);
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
        gain_db,
        pan,
        mute: spec["mute"].as_bool().unwrap_or(false),
        solo: spec["solo"].as_bool().unwrap_or(false),
        routes: parse_routes(spec, default_bus)?,
        eq,
        gate,
        compressor,
        de_esser,
        sync_offset_ms,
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
    crate::dazzle_studio_mixer_widgets::gated_loudness_lufs(&mono, output.sample_rate)
}

fn mixer_detail(
    report: &MixReport,
    output: &Soundtrack,
    topology: MixerTopology,
    widget: bool,
    resource_mode: &str,
    monitor_output_path: Option<&str>,
) -> Value {
    let base_loudness = if widget {
        widget_loudness(output)
    } else {
        report.output_loudness.integrated_lufs
    };
    let out_tp = crate::studio_audio_mixer::true_peak(&report.output);
    let mon_tp = crate::studio_audio_mixer::true_peak(&report.monitor);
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
        "bus_levels": report.bus_levels.iter().map(|bus| json!({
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
        })).collect::<Vec<_>>(),
        "track_reductions": report.track_reductions.iter().map(|track| json!({
            "name": track.name,
            "peak_db": track.peak_db,
            "rms_db": track.rms_db,
            "gate_reduction_db": track.gate_reduction_db,
            "compressor_reduction_db": track.compressor_reduction_db,
            "sidechain_reduction_db": track.sidechain_reduction_db,
            "de_esser_reduction_db": track.de_esser_reduction_db,
        })).collect::<Vec<_>>(),
        "workers": topology.cores,
        "policy": {
            "resource_mode": resource_mode,
            "cores": topology.cores,
            "memory_ceiling_bytes": topology.memory_ceiling_bytes,
            "software_caps_lifted": topology.software_caps_lifted,
            "accelerators_uncapped": topology.accelerators_uncapped,
        },
    });
    if let Some(mon_path) = monitor_output_path {
        obj["monitor_output"] = json!(mon_path);
    }
    obj
}

fn run_mixer_group(
    rate: u32,
    channels: usize,
    inputs: Vec<(ParsedTrack, Soundtrack)>,
    x: &Value,
    widget: bool,
) -> Result<(MixReport, Soundtrack, Value), String> {
    let buses = parse_buses(x, channels)?;
    let mut mixer = Mixer::new(rate);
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
        parsed.settings.channels = channels;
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
        let offset_ms = settings.sync_offset_ms;
        settings.sync_offset_ms = 0.0;
        let mut samples = output_samples(frames, channels)?;
        if offset_ms == 0.0 {
            let copy_frames = sound.frames().min(frames);
            let copy_len = copy_frames * channels;
            samples[..copy_len].copy_from_slice(&sound.samples[..copy_len]);
        } else {
            let buffer_frames = sound.frames().max(frames);
            let mut channels_buf = vec![vec![0.0; buffer_frames]; channels];
            for frame in 0..sound.frames() {
                for channel in 0..channels {
                    channels_buf[channel][frame] =
                        f64::from(sound.samples[frame * sound.channels + channel]);
                }
            }
            crate::studio_audio_mixer::apply_sync_offset(&mut channels_buf, offset_ms, rate);
            for frame in 0..frames {
                for channel in 0..channels {
                    samples[frame * channels + channel] = channels_buf[channel][frame] as f32;
                }
            }
        }
        mixer.add_track(settings).map_err(|e| e.to_string())?;
        blocks.push(Block::new(channels, samples).map_err(|e| e.to_string())?);
    }
    let report = mixer.mix(&blocks).map_err(|e| e.to_string())?;
    let output_channels = report.output.channels();
    if output_channels == 0 {
        return Err("Mixer produced no output bus".into());
    }
    let monitor_output_path = if let Some(mon_path) = x.get("monitor_output").and_then(Value::as_str) {
        if mon_path.is_empty() {
            None
        } else {
            if !mon_path.to_ascii_lowercase().ends_with(".wav") {
                return Err("monitor_output requires a WAV path".into());
            }
            if report.monitor.channels() == 0 || report.monitor.frames() == 0 {
                return Err("monitor_output requires a monitor bus".into());
            }
            let dest = Path::new(mon_path);
            if dest.exists() || x.get("output").and_then(Value::as_str) == Some(mon_path) {
                return Err("monitor_output must be a new path, distinct from output".into());
            }
            let mon_sound = Soundtrack::new(
                rate,
                report.monitor.channels(),
                report.monitor.samples().to_vec(),
            );
            write_wave(dest, &mon_sound, WaveFormat::Float32).map_err(|e| e.to_string())?;
            Some(mon_path)
        }
    } else {
        None
    };
    let output = Soundtrack::new(rate, output_channels, report.output.samples().to_vec());
    let detail = mixer_detail(
        &report,
        &output,
        mixer.topology(),
        widget,
        resource_mode.key(),
        monitor_output_path,
    );
    Ok((report, output, detail))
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
            let rate = input.sample_rate;
            let channels = input.channels;
            let buses = parse_buses(x, channels)?;
            let default_bus = buses
                .iter()
                .position(|bus| bus.destination == Destination::Output)
                .ok_or("Mixer requires an output bus")?;
            let parsed = parse_track(x, channels, default_bus, x)?;
            let (_report, output, detail) = run_mixer_group(
                rate,
                channels,
                vec![(parsed, input)],
                x,
                name == "mixer_widgets",
            )?;
            save(x, &output, detail)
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
    let mut mixer_detail: Option<Value> = None;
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
                let channels = reference.channels;
                let buses = parse_buses(x, channels)?;
                let default_bus = buses
                    .iter()
                    .position(|bus| bus.destination == Destination::Output)
                    .ok_or("Mixer requires an output bus")?;
                let mut inputs = Vec::new();
                let mut members = loaded
                    .iter()
                    .filter(|(_, index, _)| *index == track_index);
                for (spec, _, sound) in &mut members {
                    if sound.sample_rate != rate || sound.channels != channels {
                        return Err(
                            "Mixer tracks require matching sample rates and channels".into(),
                        );
                    }
                    let parsed = parse_track(spec, channels, default_bus, x)?;
                    inputs.push((parsed, sound.clone()));
                }
                let (_report, output, detail) = run_mixer_group(
                    rate,
                    channels,
                    inputs,
                    x,
                    name == "mixer_widgets",
                )?;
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
    if let Some(detail) = mixer_detail {
        saved["detail"] = detail;
    }
    Ok(saved)
}
