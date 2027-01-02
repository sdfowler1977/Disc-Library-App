//! The runtime capture settings.
//!
//! The persisted engine settings (the capture-settings file), the GUI's
//! capture choices, the environment and the command line are resolved here
//! into the settings the platform encoder is configured with. The precedence
//! is the product's standing one: the command line outranks the environment,
//! which outranks the config file, which outranks the GUI, which outranks the
//! default. Nothing here imposes a ceiling: any positive rate, frame rate,
//! keyframe interval or track count is carried through to the encoder
//! unchanged, so the full useful and hardware range works.
//!
//! The module carries no platform code, so the same resolution builds on
//! every target and the propagation can be proven on any machine, not only
//! the one that records.

use std::env;

use super::config::{default_audio_track, parse_audio_tracks, AudioTrackChoice, EngineSettings};
use super::engine::EngineMode;
use crate::overrides::{self, ExtraSettings};
use disc_os_ffi::encode_settings::{
    AudioTrackSettings, EncodeAudioCodec, EncodePixelFormat, EncodeRateControl,
    EncodeVideoCodec, VideoEncodeSettings,
};

/// The capture-settings file's name as it appears in an override source.
const CONFIG_FILE: &str = "capture-settings";

/// Resolve one setting across the config file and the GUI layers.
///
/// The capture-settings file's value counts as an explicit config choice only
/// when it differs from the default, so a file that is silent - or that holds
/// the default - lets the GUI's explicit choice take effect. An empty GUI
/// choice leaves the config file's value (or the default) in place.
fn resolve_config_gui(current: &str, default_val: &str, gui: &str) -> String {
    let cfg = if current != default_val {
        Some((CONFIG_FILE, Some(current.to_owned())))
    } else {
        None
    };
    overrides::resolve_str(None, None, cfg, gui, default_val).value
}

/// The top override layer for one setting: the command line when present,
/// otherwise the environment when it holds a non-empty value.
fn top_layer(cli_key: &str, env_key: &str) -> Option<String> {
    if let Some((_flag, value)) = overrides::get_cli_override(cli_key) {
        if !value.trim().is_empty() {
            return Some(value);
        }
    }
    let value = env::var(env_key).ok()?;
    if value.trim().is_empty() {
        None
    } else {
        Some(value)
    }
}

fn promote_u32(field: &mut u32, default: u32, gui: &str) {
    let resolved = resolve_config_gui(&field.to_string(), &default.to_string(), gui);
    if let Ok(n) = resolved.parse::<u32>() {
        *field = n;
    }
}

fn promote_str(field: &mut String, default: &str, gui: &str) {
    *field = resolve_config_gui(field, default, gui);
}

/// Keep a non-explicit (or `"auto"`) capture video codec aligned with the
/// active container's default codec (e.g. `"vp8"` for WebM, `"h264"` for MP4),
/// while never altering an explicit codec choice.
fn sync_container_default_video_codec(
    video_codec: &mut String,
    explicit: bool,
    prev_container: &str,
    new_container: &str,
) {
    if explicit {
        return;
    }
    let trimmed = video_codec.trim();
    let prev = crate::container_recording::RecordingContainer::parse(prev_container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let next = crate::container_recording::RecordingContainer::parse(new_container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let prev_default =
        crate::container_recording::RecordingVideoCodec::default_for_container(prev).key();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("h264")
        || trimmed.eq_ignore_ascii_case(prev_default)
    {
        *video_codec =
            crate::container_recording::RecordingVideoCodec::default_for_container(next)
                .key()
                .to_owned();
    }
}

/// Promote the GUI's capture choices into the engine settings.
///
/// Both modes carry the same runtime settings, so one GUI choice promotes to
/// both. The capture-settings file's explicit choices outrank the GUI; where
/// the file is silent the GUI's explicit choice takes effect.
pub fn promote_extra(engine: &mut EngineSettings, extra: &ExtraSettings) {
    let b = &mut engine.basic;
    let s = &mut engine.studio;
    let prev_basic_container = b.container.clone();
    let prev_studio_container = s.container.clone();
    promote_str(&mut s.stream_endpoint, "", &extra.capture_stream);
    promote_u32(&mut b.video_bitrate_kbps, 8_000, &extra.capture_video_bitrate_kbps);
    promote_u32(&mut s.video_bitrate_kbps, 8_000, &extra.capture_video_bitrate_kbps);
    promote_u32(&mut b.fps, 30, &extra.capture_fps);
    promote_u32(&mut s.fps, 30, &extra.capture_fps);
    promote_str(&mut b.rate_control, "vbr", &extra.capture_rate_control);
    promote_str(&mut s.rate_control, "vbr", &extra.capture_rate_control);
    let gui_codec = extra.capture_codec.trim();
    if !gui_codec.is_empty() {
        for (codec_field, explicit_field) in [
            (&mut b.video_codec, &mut b.video_codec_explicit),
            (&mut s.video_codec, &mut s.video_codec_explicit),
        ] {
            if !*explicit_field && (codec_field == "h264" || codec_field.eq_ignore_ascii_case("auto")) {
                if gui_codec.eq_ignore_ascii_case("auto") {
                    *codec_field = "auto".to_owned();
                    *explicit_field = false;
                } else {
                    *codec_field = gui_codec.to_owned();
                    *explicit_field = true;
                }
            }
        }
    }
    promote_u32(&mut b.keyframe_interval_frames, 0, &extra.capture_keyframes);
    promote_u32(&mut s.keyframe_interval_frames, 0, &extra.capture_keyframes);
    // The encoder tuning preset shapes the B-frame depth and the lookahead
    // depth wherever no explicit field chose them: the preset is the GUI's
    // choice for those depths, so an explicit field outranks it, the config
    // file outranks both and the command line outranks everything.
    let tune = extra.capture_encoder_tune.trim();
    let (tune_bframes, tune_lookahead) = match tune {
        "speed" => ("2", "2"),
        "quality" => ("4", "8"),
        "low_latency" => ("0", "0"),
        _ => ("", ""),
    };
    let gui_bframes = if extra.capture_bframes.trim().is_empty() {
        tune_bframes
    } else {
        &extra.capture_bframes
    };
    let gui_lookahead = if extra.capture_lookahead.trim().is_empty() {
        tune_lookahead
    } else {
        &extra.capture_lookahead
    };
    promote_u32(&mut b.bframes, 3, gui_bframes);
    promote_u32(&mut s.bframes, 3, gui_bframes);
    promote_u32(&mut b.lookahead_frames, 4, gui_lookahead);
    promote_u32(&mut s.lookahead_frames, 4, gui_lookahead);
    promote_str(&mut b.timing, "cfr", &extra.capture_timing);
    promote_str(&mut s.timing, "cfr", &extra.capture_timing);
    if b.container.eq_ignore_ascii_case("wmv")
        || crate::container_recording::RecordingContainer::parse(&b.container).is_none()
    {
        b.container = "mp4".to_owned();
    }
    if s.container.eq_ignore_ascii_case("wmv")
        || crate::container_recording::RecordingContainer::parse(&s.container).is_none()
    {
        s.container = "mp4".to_owned();
    }
    let gui_container = match crate::container_recording::RecordingContainer::parse(&extra.capture_container) {
        Some(c) => c.key(),
        None => "",
    };
    promote_str(&mut b.container, "mp4", gui_container);
    promote_str(&mut s.container, "mp4", gui_container);
    sync_container_default_video_codec(
        &mut b.video_codec,
        b.video_codec_explicit,
        &prev_basic_container,
        &b.container,
    );
    sync_container_default_video_codec(
        &mut s.video_codec,
        s.video_codec_explicit,
        &prev_studio_container,
        &s.container,
    );
    promote_audio(engine, extra);
}

/// Promote the GUI's audio choices.
///
/// An explicit track list in the capture-settings file outranks the GUI;
/// where the file is silent the GUI's track list - or, when the GUI set no
/// list, the default track's properties - takes effect. The number of tracks
/// is a runtime value: any count the GUI names is carried through.
fn promote_audio(engine: &mut EngineSettings, extra: &ExtraSettings) {
    if !engine.basic.audio_tracks.is_empty() || !engine.studio.audio_tracks.is_empty() {
        return;
    }
    let gui_tracks = extra.capture_audio_tracks.trim();
    if !gui_tracks.is_empty() {
        let tracks = parse_audio_tracks(gui_tracks);
        if !tracks.is_empty() {
            engine.basic.audio_tracks = tracks.clone();
            engine.studio.audio_tracks = tracks;
        }
        return;
    }
    let mut track = default_audio_track();
    let mut changed = false;
    if let Ok(hz) = extra.capture_audio_hz.trim().parse::<u32>() {
        if hz > 0 {
            track.sample_rate = hz;
            changed = true;
        }
    }
    if let Ok(ch) = extra.capture_audio_channels.trim().parse::<u32>() {
        if ch > 0 {
            track.channels = ch;
            changed = true;
        }
    }
    if let Ok(kbps) = extra.capture_audio_bitrate_kbps.trim().parse::<u32>() {
        if kbps > 0 {
            track.bitrate_kbps = kbps;
            changed = true;
        }
    }
    if changed {
        engine.basic.audio_tracks = vec![track.clone()];
        engine.studio.audio_tracks = vec![track];
    }
}

/// Apply only persisted choices. Unset registry defaults must not override
/// existing capture preferences or adjustments made in the interface.
pub fn apply_studio(
    engine: &mut EngineSettings,
    registry: &crate::settings_registry::SettingsRegistry,
) -> Result<(), String> {
    use crate::settings_registry::{Origin, SettingValue};
    use super::config::EncoderPreference;

    // Existing manual Studio sessions keep their scene and timing unless
    // automation is selected. Standard guided sessions use the same keys.
    if engine.guided.is_some() || registry.mode() == crate::settings_registry::Mode::Professional {
        engine.automation = super::config::CaptureAutomation {
            grab: registry.get_bool("capture.auto_grab").map_err(|e| e.to_string())?,
            crop: registry.get_bool("capture.auto_crop").map_err(|e| e.to_string())?,
            upscale: registry.get_bool("capture.auto_upscale").map_err(|e| e.to_string())?,
            start: registry.get_bool("capture.auto_start").map_err(|e| e.to_string())?,
            levels: registry.get_bool("capture.auto_levels").map_err(|e| e.to_string())?,
            calculate: registry.get_bool("capture.auto_calculate").map_err(|e| e.to_string())?,
        };
    }
    for (key, value) in [
        ("cap.basic.auto_start", &mut engine.basic.auto_start),
        ("cap.basic.auto_stop", &mut engine.basic.auto_stop),
        ("cap.basic.auto_crop", &mut engine.basic.auto_crop),
    ] {
        if let Ok((SettingValue::Bool(v), Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession)) =
            registry.get_with_origin(key)
        {
            *value = v;
        }
    }

    // Mode-default and user-selected recording container (`output.container`):
    // Basic Mode defaults to `mp4`; Professional Mode defaults to `hybrid_mp4`;
    // explicit user/profile/session overrides apply to both capture engines.
    let prev_basic_container = engine.basic.container.clone();
    let prev_studio_container = engine.studio.container.clone();
    if let Ok((SettingValue::Text(c), origin)) = registry.get_with_origin("output.container") {
        if let Some(parsed) = crate::container_recording::RecordingContainer::parse(&c) {
            let key = parsed.key().to_owned();
            if matches!(origin, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession) {
                engine.basic.container = key.clone();
                engine.studio.container = key;
            } else {
                // ModePreset / Default: apply mode default when no non-default container was pinned earlier.
                if engine.basic.container == "mp4" {
                    engine.basic.container = key.clone();
                }
                if engine.studio.container == "mp4" {
                    engine.studio.container = key;
                }
            }
        }
    }

    let is_explicit = |key: &str| -> Option<SettingValue> {
        let (val, origin) = registry.get_with_origin(key).ok()?;
        matches!(
            origin,
            Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession
        )
        .then_some(val)
    };
    let pixels_or_rate = |key: &str, n: i128| {
        u32::try_from(n).map_err(|_| format!("studio.json: {key} exceeds the encoder field range"))
    };

    // Broadcast / Output / Video / Audio / Stream / NLE settings from `studio.json`
    if let Some(SettingValue::Text(v)) = is_explicit("output.video_encoder") {
        let trimmed = v.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            engine.basic.video_codec = "auto".to_owned();
            engine.basic.video_codec_explicit = false;
            engine.studio.video_codec = "auto".to_owned();
            engine.studio.video_codec_explicit = false;
        } else if disc_os_ffi::encode_settings::EncodeVideoCodec::parse(trimmed).is_some()
            || crate::container_recording::RecordingVideoCodec::parse(trimmed).is_ok()
        {
            engine.basic.video_codec = trimmed.to_owned();
            engine.basic.video_codec_explicit = true;
            engine.studio.video_codec = trimmed.to_owned();
            engine.studio.video_codec_explicit = true;
        }
    }
    sync_container_default_video_codec(
        &mut engine.basic.video_codec,
        engine.basic.video_codec_explicit,
        &prev_basic_container,
        &engine.basic.container,
    );
    sync_container_default_video_codec(
        &mut engine.studio.video_codec,
        engine.studio.video_codec_explicit,
        &prev_studio_container,
        &engine.studio.container,
    );
    if let Some(SettingValue::Text(v)) = is_explicit("output.rate_control") {
        let normalized = v.trim().to_ascii_lowercase();
        let mapped = match normalized.as_str() {
            "crf" => "crf",
            "cqp" => "cqp",
            "cbr" => "cbr",
            "abr" | "vbr" | "vbr_1pass" | "vbr1pass" | "1pass" => "vbr",
            "vbr_2pass" | "vbr2" | "vbr-2pass" | "vbr2pass" | "2pass" | "two_pass" | "twopass" => "vbr_2pass",
            "lossless" => "lossless",
            other => other,
        };
        if disc_os_ffi::encode_settings::EncodeRateControl::parse(mapped).is_some() {
            engine.basic.rate_control = mapped.to_owned();
            engine.studio.rate_control = mapped.to_owned();
        }
    }
    if let Some(SettingValue::Int(v)) = is_explicit("output.video_bitrate_kbps") {
        let kbps = pixels_or_rate("output.video_bitrate_kbps", v)?;
        engine.basic.video_bitrate_kbps = kbps;
        engine.studio.video_bitrate_kbps = kbps;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("output.audio_bitrate_kbps") {
        let kbps = pixels_or_rate("output.audio_bitrate_kbps", v)?;
        engine.studio.audio_bitrate_kbps = kbps;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("capture.ad_skip_enter_frames") {
        let frames = u64::try_from(v)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| "studio.json: capture.ad_skip_enter_frames must be positive".to_owned())?;
        engine.studio.ad_skip_enter_frames = frames;
        engine.studio.ad_skip_enter_frames_explicit = true;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("capture.ad_skip_resume_frames") {
        let frames = u64::try_from(v)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| "studio.json: capture.ad_skip_resume_frames must be positive".to_owned())?;
        engine.studio.ad_skip_resume_frames = frames;
        engine.studio.ad_skip_resume_frames_explicit = true;
    }
    for &(setting_key, ..) in &super::analysis::FrameAnalysisConfig::SPECS {
        if let Some(SettingValue::Int(v)) = is_explicit(setting_key) {
            let v = i64::try_from(v)
                .map_err(|_| format!("studio.json: {setting_key} exceeds 64-bit integer range"))?;
            engine
                .studio
                .ad_skip_analysis
                .set_field(setting_key, v)
                .map_err(|e| format!("studio.json: {e}"))?;
            engine.studio.ad_skip_analysis_explicit = true;
        }
    }
    if is_explicit("video.fps_num").is_some()
        || is_explicit("video.fps_den").is_some()
        || is_explicit("video.fps_mode").is_some()
    {
        let num = registry
            .get_int("video.fps_num")
            .unwrap_or(i64::from(engine.studio.fps.max(1)))
            .max(1);
        let den = registry.get_int("video.fps_den").unwrap_or(1).max(1);
        let fps_mode = registry
            .get_text("video.fps_mode")
            .unwrap_or_else(|_| "common".to_owned());
        let resolved_fps = match fps_mode.as_str() {
            "integer" => ((num + den / 2) / den).max(1),
            "common" => {
                let ratio = (num as f64) / (den as f64);
                let common = [24i64, 25, 30, 48, 50, 60, 120, 144, 240];
                common
                    .into_iter()
                    .find(|&c| ((c as f64) - ratio).abs() <= (c as f64) * 0.015)
                    .unwrap_or_else(|| ((num + den / 2) / den).max(1))
            }
            _ => (num / den).max(1),
        };
        let fps = pixels_or_rate("video.fps_num", i128::from(resolved_fps))?;
        engine.basic.fps = fps;
        engine.studio.fps = fps;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("output.keyframe_interval_sec") {
        let sec = pixels_or_rate("output.keyframe_interval_sec", v)?;
        engine.basic.keyframe_interval_frames = sec.saturating_mul(engine.basic.fps);
        engine.studio.keyframe_interval_frames = sec.saturating_mul(engine.studio.fps);
    }
    if let Some(SettingValue::Int(v)) = is_explicit("output.bframes") {
        // Bounded by the unsigned 8-bit encoder field (`u8::MIN..=u8::MAX`, 0..=255)
        // in `ContainerEncodeOptions::bframes` and `H264Config::b_frames`.
        let bf = u8::try_from(v).map(u32::from).map_err(|_| {
            format!(
                "output.bframes value {v} is outside the 0..={} u8 encoder field range",
                u8::MAX
            )
        })?;
        engine.basic.bframes = bf;
        engine.studio.bframes = bf;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("output.lookahead_frames") {
        let la = pixels_or_rate("output.lookahead_frames", v)?;
        engine.basic.lookahead_frames = la;
        engine.studio.lookahead_frames = la;
    }
    if let Some(SettingValue::Int(v)) = is_explicit("video.output_height") {
        let h = pixels_or_rate("video.output_height", v)?;
        if h >= 2 && h % 2 == 0 {
            engine.studio.output_height = h;
        }
    }
    if let Some(SettingValue::Text(v)) = is_explicit("nle.frame_timing") {
        if v == "cfr" || v == "vfr" {
            engine.basic.timing = v.clone();
            engine.studio.timing = v;
        }
    }
    if let Some(SettingValue::Text(cf)) = is_explicit("video.color_format") {
        if matches!(cf.as_str(), "p010" | "p216") && is_explicit("output.video_encoder").is_none() {
            engine.studio.video_codec = "hevc".to_owned();
        }
    }
    // Synthesize `stream_endpoint` from `stream.protocol` + `stream.server` / `stream.service`
    // (+ `stream.key_ref`) whenever configured in `studio.json`.
    let service_preset_url = is_explicit("stream.service")
        .and_then(|v| match v {
            SettingValue::Text(s) => Some(s),
            _ => None,
        })
        .and_then(|svc| match svc.trim().to_ascii_lowercase().as_str() {
            "" | "custom" => None,
            "twitch" => Some("rtmps://live.twitch.tv/app".to_owned()),
            "youtube" => Some("rtmps://a.rtmp.youtube.com/live2".to_owned()),
            "kick" => Some("rtmps://fa723fc1b171.global-contribute.live-video.net/app".to_owned()),
            "restream" => Some("rtmps://live.restream.io/live".to_owned()),
            "srt_local" | "srt local" => Some("srt://127.0.0.1:9710".to_owned()),
            other if other.contains("://") || other.contains('.') || other.contains(':') => {
                Some(svc.trim().to_owned())
            }
            _ => None,
        });
    let explicit_server = is_explicit("stream.server").and_then(|v| match v {
        SettingValue::Text(s) if !s.trim().is_empty() => Some(s),
        _ => None,
    });
    if let Some(server_raw) = explicit_server.or(service_preset_url) {
        let server = server_raw.trim();
        if !server.is_empty() {
            let proto = registry
                .get_text("stream.protocol")
                .unwrap_or_else(|_| "rtmps".to_owned());
            let key_ref = registry.get_text("stream.key_ref").unwrap_or_default();
            let with_scheme = if server.contains("://") {
                if matches!(proto.as_str(), "rtmp" | "rtmps" | "srt") {
                    if let Some((_, rest)) = server.split_once("://") {
                        format!("{proto}://{rest}")
                    } else {
                        server.to_owned()
                    }
                } else {
                    server.to_owned()
                }
            } else {
                let scheme = match proto.as_str() {
                    "rtmp" | "rtmps" | "srt" => proto.as_str(),
                    _ => "rtmps",
                };
                format!("{scheme}://{server}")
            };
            let full = if !key_ref.trim().is_empty()
                && (with_scheme.starts_with("rtmp://") || with_scheme.starts_with("rtmps://"))
                && !with_scheme.ends_with(key_ref.trim())
            {
                format!("{}/{}", with_scheme.trim_end_matches('/'), key_ref.trim())
            } else {
                with_scheme
            };
            if full.starts_with("rtmp://")
                || full.starts_with("rtmps://")
                || full.starts_with("srt://")
            {
                engine.studio.stream_endpoint = full;
            }
        }
    }

    let studio = &mut engine.studio;
    for descriptor in registry.descriptors() {
        let key = descriptor.key;
        if !key.starts_with("cap.") && !key.starts_with("capture.") {
            continue;
        }
        let (value, origin) = registry.get_with_origin(key).map_err(|e| e.to_string())?;
        let always_sync = matches!(
            key,
            "capture.region"
                | "capture.region_mode"
                | "capture.dpi_framing"
                | "capture.window_method"
                | "capture.capture_cursor"
        );
        if !always_sync
            && !matches!(
                origin,
                Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession
            )
        {
            continue;
        }
        match (key, value) {
            ("capture.source", SettingValue::Text(v)) => {
                engine.basic.focus = super::config::MonitorFocus::parse(&v);
            }
            ("capture.region", SettingValue::Text(v)) => {
                let trimmed = v.trim();
                engine.basic.capture_region = if trimmed.is_empty() {
                    None
                } else {
                    Some(
                        super::config::parse_region_tuple(trimmed)
                            .ok_or_else(|| format!("studio.json: {key}: invalid region '{trimmed}'"))?,
                    )
                };
            }
            ("capture.region_mode", SettingValue::Text(v)) => {
                let mode = v.trim();
                if !matches!(mode, "manual" | "ai") {
                    return Err(format!("studio.json: {key}: expected manual or ai, not '{mode}'"));
                }
                engine.basic.region_mode = mode.to_owned();
            }
            ("capture.dpi_framing", SettingValue::Bool(v)) => {
                engine.basic.dpi_framing = v;
            }
            ("capture.window_method", SettingValue::Text(v)) => {
                let parsed = disc_os_ffi::capture_devices::WindowCaptureMethod::parse(&v)
                    .map_err(|e| format!("studio.json: {key}: {e}"))?;
                engine.basic.window_method = parsed.as_str().to_owned();
            }
            ("capture.capture_cursor", SettingValue::Bool(v)) => {
                engine.basic.capture_cursor = v;
            }
            ("cap.basic.fps", SettingValue::Int(v)) => engine.basic.fps = pixels_or_rate(key, v)?,
            ("cap.pro.fps", SettingValue::Int(v)) => studio.fps = pixels_or_rate(key, v)?,
            ("cap.pro.video_kbps", SettingValue::Int(v)) => studio.video_bitrate_kbps = pixels_or_rate(key, v)?,
            ("cap.pro.audio_kbps", SettingValue::Int(v)) => studio.audio_bitrate_kbps = pixels_or_rate(key, v)?,
            ("cap.pro.output_height", SettingValue::Int(v)) => studio.output_height = pixels_or_rate(key, v)?,
            ("cap.pro.upscale_height", SettingValue::Int(v)) => studio.upscale_target = (v != 0).then_some(pixels_or_rate(key, v)?),
            ("cap.pro.encoder", SettingValue::Text(v)) => studio.encoder = match v.as_str() {
                "software" => EncoderPreference::Software,
                "hardware" => EncoderPreference::Hardware,
                _ => EncoderPreference::Auto,
            },
            ("cap.pro.record", SettingValue::Bool(v)) => studio.record = v,
            ("cap.pro.endpoint", SettingValue::Text(v)) => studio.stream_endpoint = v,
            ("cap.pro.camera_effects", SettingValue::Bool(v)) => studio.camera_effects = v,
            ("cap.pro.mic_effects", SettingValue::Bool(v)) => studio.mic_effects = v,
            ("cap.pro.sdi_device", SettingValue::Text(v)) => studio.sdi_device = v,
            ("cap.pro.sdi_key_device", SettingValue::Text(v)) => studio.sdi_key_device = v,
            ("cap.pro.sdi_input_format", SettingValue::Text(v)) => studio.sdi_input_format = v,
            ("cap.pro.sdi_timecode", SettingValue::Bool(v)) => studio.sdi_timecode = v,
            ("cap.pro.sdi_timecode_source", SettingValue::Text(v)) => studio.sdi_timecode_source = v,
            ("cap.pro.sdi_timecode_drop_frame", SettingValue::Text(v)) => studio.sdi_timecode_drop_frame = v,
            ("cap.pro.sdi_key_fill", SettingValue::Bool(v)) => studio.sdi_key_fill = v,
            ("cap.pro.sdi_key_fill_mode", SettingValue::Text(v)) => studio.sdi_key_fill_mode = v,
            ("cap.pro.sdi_audio_channels", SettingValue::Text(v)) => studio.sdi_audio_channels = v,
            ("cap.pro.sdi_fixture_path", SettingValue::Text(v)) => studio.sdi_fixture_path = v,
            ("cap.pro.sdi_key_fixture_path", SettingValue::Text(v)) => studio.sdi_key_fixture_path = v,
            ("cap.pro.sdi_workers", SettingValue::Int(v)) => studio.sdi_workers = v.max(0) as usize,
            ("cap.pro.sdi_yolo", SettingValue::Bool(v)) => studio.sdi_yolo = v,
            ("cap.pro.sdi_key_fill_max_skew_ms", SettingValue::Int(v)) => {
                studio.sdi_key_fill_max_skew_ms = v.max(0) as u64;
            }
            ("cap.pro.sdi_key_fill_sync_policy", SettingValue::Text(v)) => {
                studio.sdi_key_fill_sync_policy = v;
            }
            _ => {}
        }
    }
    if let Some(SettingValue::Bool(true)) = is_explicit("enc.force_software") {
        engine.studio.encoder = EncoderPreference::Software;
    }
    Ok(())
}

/// Apply the command line and the environment over the stored values.
///
/// These are the two top layers: when one is present it replaces whatever the
/// config file and the GUI resolved to. A value is applied only when it parses
/// as the setting's own type, so a malformed override leaves the resolved
/// value in place rather than dropping the recording.
pub fn apply_overrides(engine: &mut EngineSettings) {
    let b = &mut engine.basic;
    let s = &mut engine.studio;
    let prev_basic_container = b.container.clone();
    let prev_studio_container = s.container.clone();
    if let Some(endpoint) = top_layer("capture_stream", "DISC_CAPTURE_STREAM") {
        s.stream_endpoint = endpoint;
    }
    if let Some(v) = top_layer("capture_video_bitrate_kbps", "DISC_CAPTURE_BITRATE") {
        if let Ok(n) = v.parse::<u32>() {
            b.video_bitrate_kbps = n;
            s.video_bitrate_kbps = n;
        }
    }
    if let Some(v) = top_layer("capture_fps", "DISC_CAPTURE_FPS") {
        if let Ok(n) = v.parse::<u32>() {
            b.fps = n;
            s.fps = n;
        }
    }
    if let Some(v) = top_layer("capture_rate_control", "DISC_CAPTURE_RATE_CONTROL") {
        b.rate_control = v.clone();
        s.rate_control = v;
    }
    if let Some(v) = top_layer("capture_codec", "DISC_CAPTURE_CODEC") {
        let trimmed = v.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            b.video_codec = "auto".to_owned();
            s.video_codec = "auto".to_owned();
            b.video_codec_explicit = false;
            s.video_codec_explicit = false;
        } else {
            b.video_codec = trimmed.to_owned();
            s.video_codec = trimmed.to_owned();
            b.video_codec_explicit = true;
            s.video_codec_explicit = true;
        }
    }
    if let Some(v) = top_layer("capture_keyframes", "DISC_CAPTURE_KEYFRAMES") {
        if let Ok(n) = v.parse::<u32>() {
            b.keyframe_interval_frames = n;
            s.keyframe_interval_frames = n;
        }
    }
    if let Some(v) = top_layer("capture_bframes", "DISC_CAPTURE_BFRAMES") {
        if let Ok(n) = v.parse::<u32>() {
            b.bframes = n;
            s.bframes = n;
        }
    }
    if let Some(v) = top_layer("capture_lookahead", "DISC_CAPTURE_LOOKAHEAD") {
        if let Ok(n) = v.parse::<u32>() {
            b.lookahead_frames = n;
            s.lookahead_frames = n;
        }
    }
    if let Some(v) = top_layer("capture_timing", "DISC_CAPTURE_TIMING") {
        b.timing = v.clone();
        s.timing = v;
    }
    if crate::container_recording::RecordingContainer::parse(&b.container).is_none() {
        b.container = "mp4".to_owned();
    }
    if crate::container_recording::RecordingContainer::parse(&s.container).is_none() {
        s.container = "mp4".to_owned();
    }
    if let Some(v) = top_layer("capture_container", "DISC_CAPTURE_CONTAINER") {
        if let Some(parsed) = crate::container_recording::RecordingContainer::parse(&v) {
            b.container = parsed.key().to_owned();
            s.container = parsed.key().to_owned();
        }
    }
    sync_container_default_video_codec(
        &mut b.video_codec,
        b.video_codec_explicit,
        &prev_basic_container,
        &b.container,
    );
    sync_container_default_video_codec(
        &mut s.video_codec,
        s.video_codec_explicit,
        &prev_studio_container,
        &s.container,
    );
    if let Some(v) = top_layer("capture_audio_tracks", "DISC_CAPTURE_AUDIO_TRACKS") {
        let tracks = parse_audio_tracks(&v);
        if !tracks.is_empty() {
            b.audio_tracks = tracks.clone();
            s.audio_tracks = tracks;
        }
    }
    if let Some(v) = top_layer("capture_ad_skip_enter_frames", "DISC_CAPTURE_AD_SKIP_ENTER_FRAMES") {
        if let Ok(n) = v.trim().parse::<u64>() {
            if n >= 1 {
                s.ad_skip_enter_frames = n;
                s.ad_skip_enter_frames_explicit = true;
            }
        }
    }
    if let Some(v) = top_layer("capture_ad_skip_resume_frames", "DISC_CAPTURE_AD_SKIP_RESUME_FRAMES") {
        if let Ok(n) = v.trim().parse::<u64>() {
            if n >= 1 {
                s.ad_skip_resume_frames = n;
                s.ad_skip_resume_frames_explicit = true;
            }
        }
    }
    for &(setting_key, cli_key, env_key, min, max) in &super::analysis::FrameAnalysisConfig::SPECS {
        if let Some(v) = top_layer(cli_key, env_key) {
            if let Ok(n) = v.trim().parse::<i64>() {
                if n >= min && n <= max {
                    let _ = s.ad_skip_analysis.set_field(setting_key, n);
                    s.ad_skip_analysis_explicit = true;
                }
            }
        }
    }
    if let Some(v) = top_layer("capture_source", "DISC_CAPTURE_SOURCE")
        .or_else(|| top_layer("capture_source", "DISC_LIBRARY_CAPTURE_SOURCE"))
    {
        b.focus = super::config::MonitorFocus::parse(&v);
    }
    if let Some(v) = top_layer("capture_region", "DISC_CAPTURE_REGION")
        .or_else(|| top_layer("capture_region", "DISC_LIBRARY_CAPTURE_REGION"))
    {
        if let Some(region) = super::config::parse_region_tuple(&v) {
            b.capture_region = Some(region);
        }
    }
    if let Some(v) = top_layer("capture_region_mode", "DISC_CAPTURE_REGION_MODE")
        .or_else(|| top_layer("capture_region_mode", "DISC_LIBRARY_CAPTURE_REGION_MODE"))
    {
        let trimmed = v.trim();
        if matches!(trimmed, "manual" | "ai") {
            b.region_mode = trimmed.to_owned();
        }
    }
    if let Some(v) = top_layer("capture_dpi_framing", "DISC_CAPTURE_DPI_FRAMING")
        .or_else(|| top_layer("capture_dpi_framing", "DISC_LIBRARY_CAPTURE_DPI_FRAMING"))
    {
        match v.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" | "1" => b.dpi_framing = true,
            "false" | "off" | "no" | "0" => b.dpi_framing = false,
            _ => {}
        }
    }
    if let Some(v) = top_layer("capture_window_method", "DISC_CAPTURE_WINDOW_METHOD")
        .or_else(|| top_layer("capture_window_method", "DISC_LIBRARY_CAPTURE_WINDOW_METHOD"))
    {
        if let Ok(parsed) = disc_os_ffi::capture_devices::WindowCaptureMethod::parse(&v) {
            b.window_method = parsed.as_str().to_owned();
        }
    }
    if let Some(v) = top_layer("capture_cursor", "DISC_CAPTURE_CURSOR")
        .or_else(|| top_layer("capture_cursor", "DISC_LIBRARY_CAPTURE_CURSOR"))
    {
        match v.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" | "1" => b.capture_cursor = true,
            "false" | "off" | "no" | "0" => b.capture_cursor = false,
            _ => {}
        }
    }
}

/// The runtime picture encode settings for one capture mode.
///
/// The rate, the frame rate, the rate control, the codec, the keyframe
/// interval, the B-frame count and the lookahead depth are all read from the
/// resolved engine settings and carried through unchanged - no ceiling is
/// applied here. The caller supplies the picture size and the format, which
/// are runtime facts of the source, not settings.
pub fn video_settings(
    engine: &EngineSettings,
    mode: EngineMode,
    width: u32,
    height: u32,
    pixel_format: EncodePixelFormat,
) -> VideoEncodeSettings {
    let (bitrate_kbps, fps, rate_control, codec, codec_explicit, container, keyframes, bframes, lookahead) = match mode {
        EngineMode::Standard => (
            engine.basic.video_bitrate_kbps,
            engine.basic.fps,
            engine.basic.rate_control.as_str(),
            engine.basic.video_codec.as_str(),
            engine.basic.video_codec_explicit,
            engine.basic.container.as_str(),
            engine.basic.keyframe_interval_frames,
            engine.basic.bframes,
            engine.basic.lookahead_frames,
        ),
        EngineMode::Studio => (
            engine.studio.video_bitrate_kbps,
            engine.studio.fps,
            engine.studio.rate_control.as_str(),
            engine.studio.video_codec.as_str(),
            engine.studio.video_codec_explicit,
            engine.studio.container.as_str(),
            engine.studio.keyframe_interval_frames,
            engine.studio.bframes,
            engine.studio.lookahead_frames,
        ),
    };
    let parsed_container = crate::container_recording::RecordingContainer::parse(container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let effective_codec =
        super::config::effective_capture_video_codec(codec, codec_explicit, parsed_container);
    VideoEncodeSettings {
        width,
        height,
        fps,
        bitrate_bps: u64::from(bitrate_kbps) * 1_000,
        rate_control: EncodeRateControl::parse(rate_control)
            .unwrap_or(EncodeRateControl::VariableBitrate),
        lookahead_frames: lookahead,
        bframes,
        keyframe_interval_frames: keyframes,
        codec: EncodeVideoCodec::parse(&effective_codec).unwrap_or(EncodeVideoCodec::H264),
        pixel_format,
    }
}

/// One persisted track choice as the runtime audio track settings.
fn audio_track_settings(choice: &AudioTrackChoice) -> AudioTrackSettings {
    AudioTrackSettings {
        codec: EncodeAudioCodec::parse(&choice.codec).unwrap_or(EncodeAudioCodec::Aac),
        sample_rate: choice.sample_rate,
        channels: choice.channels,
        bits_per_sample: choice.bits_per_sample,
        bitrate_bps: u64::from(choice.bitrate_kbps) * 1_000,
    }
}

/// The runtime audio tracks for one capture mode.
///
/// The number of tracks is a runtime value: every track the resolved settings
/// name is carried through, and an empty list falls back to the engine's own
/// default track rather than a fixed single-track shape.
pub fn audio_tracks(engine: &EngineSettings, mode: EngineMode) -> Vec<AudioTrackSettings> {
    let choices = match mode {
        EngineMode::Standard => &engine.basic.audio_tracks,
        EngineMode::Studio => &engine.studio.audio_tracks,
    };
    if choices.is_empty() {
        let mut track = default_audio_track();
        if mode == EngineMode::Studio && engine.automation.calculate {
            track.bitrate_kbps = engine.studio.audio_bitrate_kbps;
        }
        return vec![audio_track_settings(&track)];
    }
    choices.iter().map(audio_track_settings).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shared lock for tests that move the process environment, so two
    /// of them never race over the same variable.
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        use std::sync::{Mutex, OnceLock};
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn basic_engine() -> EngineSettings {
        let mut engine = EngineSettings::default();
        engine.basic.video_bitrate_kbps = 250_000;
        engine.basic.fps = 240;
        engine.basic.rate_control = "cqp".to_owned();
        engine.basic.video_codec = "hevc".to_owned();
        engine.basic.keyframe_interval_frames = 600;
        engine.basic.bframes = 4;
        engine.basic.lookahead_frames = 8;
        engine.basic.timing = "cfr".to_owned();
        engine
    }

    #[test]
    fn an_uncapped_rate_and_frame_rate_reach_the_encoder_settings() {
        let engine = basic_engine();
        let video = video_settings(&engine, EngineMode::Standard, 3840, 2160, EncodePixelFormat::Nv12);
        // 250,000 kbps is far beyond any product ceiling and is carried whole.
        assert_eq!(video.bitrate_bps, 250_000_000);
        assert_eq!(video.bitrate_attr(), 250_000_000);
        // 240 fps is carried whole, and the constant frame rate timeline is
        // exact at that rate.
        assert_eq!(video.fps, 240);
        assert_eq!(video.frame_timestamp_hns(240), 10_000_000);
        assert_eq!(video.frame_timestamp_hns(0), 0);
        // The rate control and the codec are the user's choices, not defaults.
        assert_eq!(video.rate_control, EncodeRateControl::ConstantQuantizer);
        assert_eq!(video.codec, EncodeVideoCodec::Hevc);
        assert_eq!(video.keyframe_interval_frames, 600);
        assert_eq!(video.bframes, 4);
        assert_eq!(video.lookahead_frames, 8);
        assert_eq!(video.width, 3840);
        assert_eq!(video.height, 2160);
    }

    #[test]
    fn a_six_track_audio_list_reaches_the_encoder_settings() {
        let mut engine = EngineSettings::default();
        engine.basic.audio_tracks = (0..6)
            .map(|i| AudioTrackChoice {
                codec: if i % 2 == 0 { "aac" } else { "pcm" }.to_owned(),
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: 16,
                bitrate_kbps: 192 + i * 64,
            })
            .collect();
        let tracks = audio_tracks(&engine, EngineMode::Standard);
        assert_eq!(tracks.len(), 6);
        assert_eq!(tracks[0].codec, EncodeAudioCodec::Aac);
        assert_eq!(tracks[1].codec, EncodeAudioCodec::Pcm);
        assert_eq!(tracks[5].bitrate_bps, (192 + 5 * 64) as u64 * 1_000);
    }

    #[test]
    fn an_empty_track_list_falls_back_to_the_default_track() {
        let engine = EngineSettings::default();
        let tracks = audio_tracks(&engine, EngineMode::Standard);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].codec, EncodeAudioCodec::Aac);
        assert_eq!(tracks[0].sample_rate, 48_000);
        assert_eq!(tracks[0].channels, 2);
        assert_eq!(tracks[0].bitrate_bps, 192_000);
    }

    #[test]
    fn the_gui_choice_is_promoted_into_the_engine() {
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        let mut engine = EngineSettings::default();
        let mut extra = ExtraSettings::default();
        extra.capture_video_bitrate_kbps = "60000".into();
        extra.capture_fps = "120".into();
        extra.capture_rate_control = "lossless".into();
        extra.capture_codec = "av1".into();
        extra.capture_timing = "cfr".into();
        extra.capture_audio_tracks = "aac:48000:2:16:256;pcm:48000:2:16:0".into();
        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.video_bitrate_kbps, 60_000);
        assert_eq!(engine.studio.video_bitrate_kbps, 60_000);
        assert_eq!(engine.basic.fps, 120);
        assert_eq!(engine.basic.rate_control, "lossless");
        assert_eq!(engine.basic.video_codec, "av1");
        assert_eq!(engine.basic.audio_tracks.len(), 2);
        let video = video_settings(&engine, EngineMode::Standard, 1920, 1080, EncodePixelFormat::Nv12);
        assert_eq!(video.bitrate_bps, 60_000_000);
        assert_eq!(video.fps, 120);
        assert_eq!(video.rate_control, EncodeRateControl::Lossless);
        assert_eq!(video.codec, EncodeVideoCodec::Av1);
    }

    #[test]
    fn the_encoder_tuning_preset_reaches_the_engine() {
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        // The preset shapes the depths wherever no explicit field chose them.
        for (tune, bframes, lookahead) in [
            ("speed", 2u32, 2u32),
            ("quality", 4, 8),
            ("low_latency", 0, 0),
        ] {
            let mut engine = EngineSettings::default();
            let mut extra = ExtraSettings::default();
            extra.capture_encoder_tune = tune.into();
            promote_extra(&mut engine, &extra);
            assert_eq!(engine.basic.bframes, bframes, "tune {tune}");
            assert_eq!(engine.basic.lookahead_frames, lookahead, "tune {tune}");
            assert_eq!(engine.studio.bframes, bframes, "tune {tune}");
            assert_eq!(engine.studio.lookahead_frames, lookahead, "tune {tune}");
        }
        // An explicit field outranks the preset...
        let mut engine = EngineSettings::default();
        let mut extra = ExtraSettings::default();
        extra.capture_encoder_tune = "speed".into();
        extra.capture_bframes = "8".into();
        extra.capture_lookahead = "16".into();
        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.bframes, 8);
        assert_eq!(engine.basic.lookahead_frames, 16);
        // ...and the config file outranks both.
        let mut engine = EngineSettings::default();
        engine.basic.bframes = 6;
        engine.basic.lookahead_frames = 12;
        let mut extra = ExtraSettings::default();
        extra.capture_encoder_tune = "speed".into();
        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.bframes, 6);
        assert_eq!(engine.basic.lookahead_frames, 12);
        // The auto preset leaves the engine's own defaults standing.
        let mut engine = EngineSettings::default();
        let mut extra = ExtraSettings::default();
        extra.capture_encoder_tune = "".into();
        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.bframes, 3);
        assert_eq!(engine.basic.lookahead_frames, 4);
    }

    #[test]
    fn the_config_file_choice_outranks_the_gui() {
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        let mut engine = EngineSettings::default();
        // A hand-edited config file chose 50,000 kbps; it differs from the
        // default, so it outranks the GUI's 8,000.
        engine.basic.video_bitrate_kbps = 50_000;
        let mut extra = ExtraSettings::default();
        extra.capture_video_bitrate_kbps = "8000".into();
        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.video_bitrate_kbps, 50_000);
    }

    #[test]
    fn the_command_line_outranks_the_environment_and_the_gui() {
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        let _guard = std::env::set_var("DISC_CAPTURE_FPS", "60");
        let mut engine = EngineSettings::default();
        let mut extra = ExtraSettings::default();
        extra.capture_fps = "30".into();
        promote_extra(&mut engine, &extra);
        // The environment alone would win over the GUI.
        apply_overrides(&mut engine);
        assert_eq!(engine.basic.fps, 60);
        // The command line outranks the environment.
        overrides::set_cli_override("capture_fps", "--capture-fps", "144");
        let mut engine2 = EngineSettings::default();
        apply_overrides(&mut engine2);
        assert_eq!(engine2.basic.fps, 144);
        overrides::clear_cli_overrides();
        std::env::remove_var("DISC_CAPTURE_FPS");
    }

    #[test]
    fn capture_container_stays_mp4_across_legacy_and_runtime_overrides() {
        let _lock = env_lock();
        let mut engine = EngineSettings::default();
        engine.basic.container = "wmv".to_owned();
        engine.studio.container = "wmv".to_owned();
        let mut extra = ExtraSettings::default();
        extra.capture_container = "wmv".to_owned();

        promote_extra(&mut engine, &extra);
        assert_eq!(engine.basic.container, "mp4");
        assert_eq!(engine.studio.container, "mp4");

        apply_overrides(&mut engine);
        assert_eq!(engine.basic.container, "mp4");
        assert_eq!(engine.studio.container, "mp4");
    }

    #[test]
    fn the_constant_frame_rate_timeline_is_exact_at_any_rate() {
        // The default timing is the constant frame rate timeline an editor
        // expects: frame n starts at n / fps seconds, exactly.
        let engine = EngineSettings::default();
        assert_eq!(engine.basic.timing, "cfr");
        for fps in [30u32, 60, 120, 144, 240] {
            let video = VideoEncodeSettings {
                width: 1920,
                height: 1080,
                fps,
                bitrate_bps: 8_000_000,
                rate_control: EncodeRateControl::VariableBitrate,
                lookahead_frames: 4,
                bframes: 3,
                keyframe_interval_frames: 0,
                codec: EncodeVideoCodec::H264,
                pixel_format: EncodePixelFormat::Nv12,
            };
            assert_eq!(video.frame_timestamp_hns(0), 0);
            assert_eq!(video.frame_timestamp_hns(fps as u64), 10_000_000);
            assert!(video.frame_duration_hns() > 0);
        }
    }

    #[test]
    fn apply_studio_restores_non_default_basic_encoder_preference() {
        use super::super::config::EncoderPreference;
        use crate::settings_registry::{Mode, SettingValue, SettingsRegistry};

        // 1. Both-modes `enc.force_software=true` in Basic mode selects Software encoder.
        let mut reg_basic = SettingsRegistry::new();
        reg_basic.set_mode(Mode::Standard);
        reg_basic
            .set_user("enc.force_software", SettingValue::Bool(true))
            .unwrap();
        let mut engine_basic = EngineSettings::default();
        apply_studio(&mut engine_basic, &reg_basic).unwrap();
        assert_eq!(engine_basic.studio.encoder, EncoderPreference::Software);
        assert_eq!(engine_basic.basic.container, "mp4");

        // 2. Non-default `cap.pro.encoder` persisted from Professional mode survives
        //    switching back to Basic mode and is restored into EngineSettings.
        for (raw, expected) in [
            ("software", EncoderPreference::Software),
            ("hardware", EncoderPreference::Hardware),
        ] {
            let mut reg = SettingsRegistry::new();
            reg.set_mode(Mode::Professional);
            reg.set_user("cap.pro.encoder", SettingValue::Text(raw.into()))
                .unwrap();
            reg.set_mode(Mode::Standard);
            let mut engine = EngineSettings::default();
            apply_studio(&mut engine, &reg).unwrap();
            assert_eq!(engine.studio.encoder, expected);
            assert_eq!(engine.basic.container, "mp4");
        }
    }

    #[test]
    fn apply_studio_preserves_crf_distinct_from_cqp_and_vbr_2pass() {
        use crate::settings_registry::{SettingValue, SettingsRegistry};

        let mut reg = SettingsRegistry::new();
        reg.set_user("output.rate_control", SettingValue::Text("crf".into()))
            .expect("set output.rate_control=crf");
        let mut engine = EngineSettings::default();
        apply_studio(&mut engine, &reg).expect("apply_studio crf");
        assert_eq!(engine.basic.rate_control, "crf");
        assert_eq!(engine.studio.rate_control, "crf");
        assert_eq!(
            video_settings(&engine, EngineMode::Standard, 1920, 1080, EncodePixelFormat::Nv12)
                .rate_control,
            EncodeRateControl::ConstantRateFactor
        );
        assert_eq!(
            video_settings(&engine, EngineMode::Studio, 1920, 1080, EncodePixelFormat::Nv12)
                .rate_control,
            EncodeRateControl::ConstantRateFactor
        );

        reg.set_user("output.rate_control", SettingValue::Text("cqp".into()))
            .expect("set output.rate_control=cqp");
        let mut engine_cqp = EngineSettings::default();
        apply_studio(&mut engine_cqp, &reg).expect("apply_studio cqp");
        assert_eq!(engine_cqp.basic.rate_control, "cqp");
        assert_eq!(engine_cqp.studio.rate_control, "cqp");
        assert_eq!(
            video_settings(&engine_cqp, EngineMode::Studio, 1920, 1080, EncodePixelFormat::Nv12)
                .rate_control,
            EncodeRateControl::ConstantQuantizer
        );

        reg.set_user("output.rate_control", SettingValue::Text("vbr_2pass".into()))
            .expect("set output.rate_control=vbr_2pass");
        let mut engine_vbr2 = EngineSettings::default();
        apply_studio(&mut engine_vbr2, &reg).expect("apply_studio vbr_2pass");
        assert_eq!(engine_vbr2.basic.rate_control, "vbr_2pass");
        assert_eq!(engine_vbr2.studio.rate_control, "vbr_2pass");
        assert_eq!(
            video_settings(&engine_vbr2, EngineMode::Studio, 1920, 1080, EncodePixelFormat::Nv12)
                .rate_control,
            EncodeRateControl::VariableBitrate2Pass
        );
    }

    #[test]
    fn ad_skip_debounce_propagates_from_studio_registry_and_cli_without_cap() {
        use crate::settings_registry::{SettingValue, SettingsRegistry};
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_ENTER_FRAMES");
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_RESUME_FRAMES");

        let mut reg = SettingsRegistry::new();
        reg.set_user("capture.ad_skip_enter_frames", SettingValue::Int(120_000))
            .expect("uncapped enter frames accepted");
        reg.set_user("capture.ad_skip_resume_frames", SettingValue::Int(80_000))
            .expect("uncapped resume frames accepted");
        let mut engine = EngineSettings::default();
        apply_studio(&mut engine, &reg).expect("apply_studio debounce");
        assert_eq!(engine.studio.ad_skip_enter_frames, 120_000);
        assert_eq!(engine.studio.ad_skip_resume_frames, 80_000);
        assert!(engine.studio.ad_skip_enter_frames_explicit);
        assert!(engine.studio.ad_skip_resume_frames_explicit);

        overrides::set_cli_override(
            "capture_ad_skip_enter_frames",
            "--capture-ad-skip-enter-frames",
            "3",
        );
        overrides::set_cli_override(
            "capture_ad_skip_resume_frames",
            "--capture-ad-skip-resume-frames",
            "2",
        );
        apply_overrides(&mut engine);
        assert_eq!(engine.studio.ad_skip_enter_frames, 3);
        assert_eq!(engine.studio.ad_skip_resume_frames, 2);
        overrides::clear_cli_overrides();
    }

    #[test]
    fn webm_default_codec_resolves_vp8_across_settings_and_overrides_while_rejecting_explicit_incompatible() {
        use crate::container_recording::{RecordingContainer, RecordingVideoCodec};
        use crate::settings_registry::{SettingValue, SettingsRegistry};
        let _lock = env_lock();
        overrides::clear_cli_overrides();
        std::env::remove_var("DISC_CAPTURE_CONTAINER");
        std::env::remove_var("DISC_CAPTURE_CODEC");

        // 1. Selecting WebM in studio.json without setting output.video_encoder resolves VP8
        //    for both Basic and Studio engines and through video_settings().
        let mut reg = SettingsRegistry::new();
        reg.set_user("output.container", SettingValue::Text("webm".into()))
            .unwrap();
        let mut engine = EngineSettings::default();
        apply_studio(&mut engine, &reg).unwrap();
        assert_eq!(engine.basic.container, "webm");
        assert_eq!(engine.studio.container, "webm");
        assert_eq!(engine.basic.video_codec, "vp8");
        assert_eq!(engine.studio.video_codec, "vp8");
        assert!(!engine.basic.video_codec_explicit);
        assert!(!engine.studio.video_codec_explicit);
        assert!(engine.validate().is_ok());
        assert_eq!(
            video_settings(&engine, EngineMode::Standard, 320, 240, EncodePixelFormat::Nv12).codec,
            EncodeVideoCodec::Vp8
        );
        assert_eq!(
            video_settings(&engine, EngineMode::Studio, 320, 240, EncodePixelFormat::Nv12).codec,
            EncodeVideoCodec::Vp8
        );

        // 2. Explicit output.video_encoder = "auto" on WebM also resolves VP8.
        reg.set_user("output.video_encoder", SettingValue::Text("auto".into()))
            .unwrap();
        let mut auto_engine = EngineSettings::default();
        apply_studio(&mut auto_engine, &reg).unwrap();
        assert_eq!(auto_engine.basic.video_codec, "vp8");
        assert_eq!(auto_engine.studio.video_codec, "vp8");
        assert!(!auto_engine.basic.video_codec_explicit);
        assert!(!auto_engine.studio.video_codec_explicit);
        assert_eq!(
            video_settings(&auto_engine, EngineMode::Standard, 320, 240, EncodePixelFormat::Nv12)
                .codec,
            EncodeVideoCodec::Vp8
        );

        // 3. Explicit compatible codecs (vp8, av1) on WebM are preserved.
        for (raw, expected) in [("vp8", EncodeVideoCodec::Vp8), ("av1", EncodeVideoCodec::Av1)] {
            reg.set_user("output.video_encoder", SettingValue::Text(raw.into()))
                .unwrap();
            let mut compat_engine = EngineSettings::default();
            apply_studio(&mut compat_engine, &reg).unwrap();
            assert_eq!(compat_engine.basic.video_codec, raw);
            assert_eq!(compat_engine.studio.video_codec, raw);
            assert!(compat_engine.basic.video_codec_explicit);
            assert!(compat_engine.studio.video_codec_explicit);
            assert_eq!(
                video_settings(
                    &compat_engine,
                    EngineMode::Standard,
                    320,
                    240,
                    EncodePixelFormat::Nv12
                )
                .codec,
                expected
            );
            assert!(
                RecordingVideoCodec::parse_for_container(
                    &compat_engine.basic.effective_video_codec(RecordingContainer::WebM),
                    RecordingContainer::WebM
                )
                .unwrap()
                .validate_for_container(RecordingContainer::WebM)
                .is_ok()
            );
        }

        // 4. Explicit incompatible codecs (h264, hevc) on WebM are preserved and rejected by WebM.
        for (raw, expected) in [("h264", EncodeVideoCodec::H264), ("hevc", EncodeVideoCodec::Hevc)]
        {
            reg.set_user("output.video_encoder", SettingValue::Text(raw.into()))
                .unwrap();
            let mut bad_engine = EngineSettings::default();
            apply_studio(&mut bad_engine, &reg).unwrap();
            assert_eq!(bad_engine.basic.video_codec, raw);
            assert_eq!(bad_engine.studio.video_codec, raw);
            assert!(bad_engine.basic.video_codec_explicit);
            assert!(bad_engine.studio.video_codec_explicit);
            assert_eq!(
                video_settings(
                    &bad_engine,
                    EngineMode::Standard,
                    320,
                    240,
                    EncodePixelFormat::Nv12
                )
                .codec,
                expected
            );
            assert!(
                RecordingVideoCodec::parse_for_container(
                    &bad_engine.basic.effective_video_codec(RecordingContainer::WebM),
                    RecordingContainer::WebM
                )
                .unwrap()
                .validate_for_container(RecordingContainer::WebM)
                .is_err(),
                "explicit {raw} must remain incompatible with WebM"
            );
        }

        // 5. CLI override --capture-codec auto overrides an explicit h264 registry choice back to VP8.
        overrides::set_cli_override("capture_codec", "--capture-codec", "auto");
        let mut override_engine = EngineSettings::default();
        apply_studio(&mut override_engine, &reg).unwrap();
        apply_overrides(&mut override_engine);
        assert_eq!(override_engine.basic.video_codec, "vp8");
        assert_eq!(override_engine.studio.video_codec, "vp8");
        assert!(!override_engine.basic.video_codec_explicit);
        // Switching container back to mp4 without an explicit codec returns to h264.
        overrides::set_cli_override("capture_container", "--capture-container", "mp4");
        apply_overrides(&mut override_engine);
        assert_eq!(override_engine.basic.container, "mp4");
        assert_eq!(override_engine.basic.video_codec, "h264");
        assert_eq!(override_engine.studio.video_codec, "h264");
        overrides::clear_cli_overrides();

        // 6. GUI ExtraSettings with capture_container="webm" and empty codec resolves VP8,
        //    while explicit capture_codec="h264" is preserved as explicit.
        let mut gui_default = EngineSettings::default();
        let mut extra_default = ExtraSettings::default();
        extra_default.capture_container = "webm".into();
        promote_extra(&mut gui_default, &extra_default);
        assert_eq!(gui_default.basic.container, "webm");
        assert_eq!(gui_default.basic.video_codec, "vp8");
        assert!(!gui_default.basic.video_codec_explicit);

        let mut gui_h264 = EngineSettings::default();
        let mut extra_h264 = ExtraSettings::default();
        extra_h264.capture_container = "webm".into();
        extra_h264.capture_codec = "h264".into();
        promote_extra(&mut gui_h264, &extra_h264);
        assert_eq!(gui_h264.basic.video_codec, "h264");
        assert!(gui_h264.basic.video_codec_explicit);

        // 7. Non-WebM containers still default to H.264 with unset or auto encoder.
        for container in ["mp4", "hybrid_mp4", "fmp4", "mkv", "mov", "ts", "flv"] {
            let mut other_reg = SettingsRegistry::new();
            other_reg
                .set_user("output.container", SettingValue::Text(container.into()))
                .unwrap();
            other_reg
                .set_user("output.video_encoder", SettingValue::Text("auto".into()))
                .unwrap();
            let mut other_engine = EngineSettings::default();
            apply_studio(&mut other_engine, &other_reg).unwrap();
            assert_eq!(other_engine.basic.video_codec, "h264", "{container}");
            assert_eq!(other_engine.studio.video_codec, "h264", "{container}");
            assert_eq!(
                video_settings(
                    &other_engine,
                    EngineMode::Standard,
                    320,
                    240,
                    EncodePixelFormat::Nv12
                )
                .codec,
                EncodeVideoCodec::H264,
                "{container}"
            );
        }
    }
}
