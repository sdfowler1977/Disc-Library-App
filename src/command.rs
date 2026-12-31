use crate::{disc::*, media, queue::*};
use std::{fs, path::Path, sync::mpsc};

fn explicit_weights(value: &str) -> R<std::path::PathBuf> {
    if value.starts_with("--") {
        return Err("--weights requires a file path".into());
    }
    let path = std::path::absolute(value).msg()?;
    if !path.is_file() {
        return Err(format!(
            "Weight file does not exist or is not a regular file: {}",
            path.display()
        ));
    }
    fs::File::open(&path)
        .map_err(|e| format!("Cannot read weight file {}: {e}", path.display()))?;
    Ok(path)
}

/// The runtime capture overrides the command line carries. Every flag names
/// a setting the capture engine resolves at the top of the precedence chain,
/// above the environment, the config file and the GUI; any positive value
/// works, because the command line holds no ceiling. Both the `--flag VALUE`
/// and the `--flag=VALUE` shapes are accepted.
fn capture_cli_overrides(a: &[String]) -> R<Vec<String>> {
    use crate::overrides::set_cli_override;
    const FLAGS: [(&str, &str); 33] = [
        ("--capture-bitrate", "capture_video_bitrate_kbps"),
        ("--capture-fps", "capture_fps"),
        ("--capture-rate-control", "capture_rate_control"),
        ("--capture-codec", "capture_codec"),
        ("--capture-keyframes", "capture_keyframes"),
        ("--capture-bframes", "capture_bframes"),
        ("--capture-lookahead", "capture_lookahead"),
        ("--capture-timing", "capture_timing"),
        ("--capture-container", "capture_container"),
        ("--capture-audio-tracks", "capture_audio_tracks"),
        ("--capture-audio-hz", "capture_audio_hz"),
        ("--capture-audio-channels", "capture_audio_channels"),
        ("--capture-audio-bitrate", "capture_audio_bitrate_kbps"),
        (
            "--capture-ad-skip-enter-frames",
            "capture_ad_skip_enter_frames",
        ),
        (
            "--capture-ad-skip-resume-frames",
            "capture_ad_skip_resume_frames",
        ),
        ("--capture-ad-skip-chroma-min", "capture_ad_skip_chroma_min"),
        ("--capture-ad-skip-luma-min", "capture_ad_skip_luma_min"),
        ("--capture-ad-skip-motion-min", "capture_ad_skip_motion_min"),
        (
            "--capture-ad-skip-black-luma-max",
            "capture_ad_skip_black_luma_max",
        ),
        (
            "--capture-ad-skip-dark-luma-max",
            "capture_ad_skip_dark_luma_max",
        ),
        (
            "--capture-ad-skip-bright-luma-min",
            "capture_ad_skip_bright_luma_min",
        ),
        (
            "--capture-ad-skip-dark-scene-luma-max",
            "capture_ad_skip_dark_scene_luma_max",
        ),
        (
            "--capture-ad-skip-dark-pct-min",
            "capture_ad_skip_dark_pct_min",
        ),
        (
            "--capture-ad-skip-grayscale-chroma-max",
            "capture_ad_skip_grayscale_chroma_max",
        ),
        (
            "--capture-ad-skip-low-sat-chroma-max",
            "capture_ad_skip_low_sat_chroma_max",
        ),
        (
            "--capture-ad-skip-static-motion-max",
            "capture_ad_skip_static_motion_max",
        ),
        (
            "--capture-ad-skip-audio-gate-dbfs-tenths",
            "capture_ad_skip_audio_gate_dbfs_tenths",
        ),
        (
            "--capture-ad-skip-audio-loud-dbfs-tenths",
            "capture_ad_skip_audio_loud_dbfs_tenths",
        ),
        (
            "--capture-ad-skip-credits-dark-pct-min",
            "capture_ad_skip_credits_dark_pct_min",
        ),
        (
            "--capture-ad-skip-credits-bright-pct-min",
            "capture_ad_skip_credits_bright_pct_min",
        ),
        (
            "--capture-ad-skip-credits-bright-pct-max",
            "capture_ad_skip_credits_bright_pct_max",
        ),
        (
            "--capture-ad-skip-credits-chroma-max",
            "capture_ad_skip_credits_chroma_max",
        ),
        (
            "--capture-ad-skip-credits-motion-min",
            "capture_ad_skip_credits_motion_min",
        ),
    ];
    for (index, value) in a.iter().enumerate() {
        let container = if value == "--capture-container" {
            a.get(index + 1)
                .filter(|next| !next.starts_with("--"))
                .map(String::as_str)
        } else {
            value.strip_prefix("--capture-container=")
        };
        if let Some(container) = container {
            if crate::container_recording::RecordingContainer::parse(container).is_none() {
                return Err(format!(
                    "--capture-container must be one of hybrid_mp4, mp4, mkv, mov, ts, flv or fmp4, not {container:?}"
                ));
            }
        }
        for flag in [
            "--capture-ad-skip-enter-frames",
            "--capture-ad-skip-resume-frames",
        ] {
            let raw = if value == flag {
                Some(
                    a.get(index + 1)
                        .filter(|next| !next.starts_with("--"))
                        .map(String::as_str)
                        .ok_or_else(|| format!("{flag} requires a positive whole number"))?,
                )
            } else {
                value.strip_prefix(&format!("{flag}="))
            };
            if let Some(raw) = raw {
                let parsed = raw.trim().parse::<u64>().ok().filter(|&n| n >= 1);
                if parsed.is_none() {
                    return Err(format!(
                        "{flag} must be a positive whole number, not {raw:?}"
                    ));
                }
            }
        }
        for &(_, cli_key, _, min, max) in
            &crate::screen_capture::analysis::FrameAnalysisConfig::SPECS
        {
            let flag = format!("--{}", cli_key.replace('_', "-"));
            let raw = if value == &flag {
                Some(
                    a.get(index + 1)
                        .filter(|next| !next.starts_with("--"))
                        .map(String::as_str)
                        .ok_or_else(|| {
                            format!("{flag} requires an integer between {min} and {max}")
                        })?,
                )
            } else {
                value.strip_prefix(&format!("{flag}="))
            };
            if let Some(raw) = raw {
                let parsed = raw
                    .trim()
                    .parse::<i64>()
                    .ok()
                    .filter(|&n| n >= min && n <= max);
                if parsed.is_none() {
                    return Err(format!(
                        "{flag} must be an integer between {min} and {max}, not {raw:?}"
                    ));
                }
            }
        }
    }
    for (flag, key) in FLAGS {
        if let Some(i) = a.iter().position(|s| s == flag) {
            if let Some(v) = a.get(i + 1).filter(|v| !v.starts_with("--")) {
                set_cli_override(key, flag, v);
            }
        }
        let attached = format!("{flag}=");
        for s in a.iter() {
            if let Some(v) = s.strip_prefix(attached.as_str()) {
                set_cli_override(key, flag, v);
            }
        }
    }
    let mut filtered = Vec::with_capacity(a.len());
    let mut idx = 0;
    while idx < a.len() {
        let token = &a[idx];
        if idx > 0 && FLAGS.iter().any(|(flag, _)| token == flag) {
            if a.get(idx + 1).is_some_and(|next| !next.starts_with("--")) {
                idx += 2;
            } else {
                idx += 1;
            }
            continue;
        }
        if idx > 0
            && FLAGS.iter().any(|(flag, _)| {
                token.starts_with(flag) && token.as_bytes().get(flag.len()) == Some(&b'=')
            })
        {
            idx += 1;
            continue;
        }
        filtered.push(token.clone());
        idx += 1;
    }
    Ok(filtered)
}

fn capture_test_duration(value: Option<&str>) -> R<u64> {
    let Some(value) = value else {
        return Ok(2);
    };
    let seconds = value
        .parse::<u64>()
        .map_err(|_| "Capture duration must be a positive whole number of seconds".to_owned())?;
    if seconds == 0 {
        return Err("Capture duration must be a positive whole number of seconds".to_owned());
    }
    Ok(seconds)
}

#[inline(never)]
fn cli_widget_diagnostics() -> R<String> {
    let operations = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: serde_json::Value =
        serde_json::from_str(operations).map_err(|e| format!("Operations declaration: {e}"))?;
    if document["content_digest"] != crate::capture_studio_widgets::canonical_digest(operations) {
        return Err("Operations declaration digest mismatch".into());
    }
    crate::capture_studio_widgets::diagnose_shipped_declarations()
        .map_err(|e| format!("the shipped capture studio widget declarations drifted: {e}"))?;
    disc_library::studio_shell::validate_shipped_studio_shell()
        .map_err(|e| format!("the shipped studio shell declarations drifted: {e}"))?;
    disc_library::hdr_replay_widgets::validate_shipped_declarations()
        .map_err(|e| format!("the shipped tone map and replay clip declarations drifted: {e}"))?;
    crate::codec_widgets::validate_shipped_codec_declarations()
        .map_err(|e| format!("the shipped codec widget declarations drifted: {e}"))?;
    crate::jpeg2000_widgets::validate_shipped_declaration()
        .map_err(|e| format!("the shipped jpeg2000 codec widget declaration drifted: {e}"))?;
    crate::monitor_picker::diagnose_shipped_declaration()
        .map_err(|e| format!("the shipped capture monitor picker declaration drifted: {e}"))?;
    crate::restore_widgets::validate_shipped_restore_declarations()
        .map_err(|e| format!("the shipped restore declarations drifted: {e}"))?;
    crate::scaling_widgets::validate_shipped_scaling_declarations()
        .map_err(|e| format!("display scale declaration: {e}"))?;
    disc_library::sdi_widgets::diagnose_shipped_declaration()
        .map_err(|e| format!("the shipped SDI input widget declaration drifted: {e}"))?;
    Ok("Widget declarations verified".to_owned())
}

#[inline(never)]
fn cli_operation(name: &str, args: &[String]) -> R<String> {
    let input = crate::engine_cli::operation_arguments(name, args)?;
    let watch_start = name == "render_queue"
        && serde_json::from_str::<serde_json::Value>(&input)
            .is_ok_and(|value| value["action"] == "watch_start");
    let dlna_start = name == "dlna"
        && serde_json::from_str::<serde_json::Value>(&input)
            .is_ok_and(|value| value["action"] == "start");
    let watch_folder_stream = name == "watch_folder_auto_convert"
        && serde_json::from_str::<serde_json::Value>(&input).is_ok_and(|value| {
            value["action"] == "watch"
                && value.get("duration_ms").and_then(|v| v.as_u64()).is_none()
        });
    if watch_folder_stream {
        let resolved = crate::engine_cli::operation_input(name, &input, false)?;
        let summary = crate::watch_folder_convert_live::watch_cli_stream(&resolved)?;
        return Ok(summary.to_string());
    }
    if matches!(
        name,
        "tiff_sequence_export"
            | "tga_sequence_export"
            | "live_highlight_clips"
            | "media_version_grouping"
            | "generation_loss_detection"
            | "combing_detection"
            | "bloom_effect"
            | "audio_vibrato"
    ) {
        disc_os_ffi::fs::install_shutdown_handler();
    }
    let run = || crate::engine_cli::operation(name, &input);
    // The GNU startup thread on x86 Windows uses extended x87 precision.
    // Run loudness analysis with the same binary64 math environment as
    // the server and parallel track workers, including single-track files.
    let result = if cfg!(all(
        windows,
        target_env = "gnu",
        any(target_arch = "x86", target_arch = "x86_64")
    )) && name == "audio_loudness"
    {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .spawn_scoped(scope, run)
                .map_err(|e| format!("Start loudness worker: {e}"))?
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })?
    } else {
        run()?
    };
    if name == "per_app_audio" && result["recording"] == true {
        // A one-shot process must retain the endpoint and writer until interruption.
        return crate::per_app_audio::wait_for_console(
            result["label"].as_str().ok_or("Missing track label")?,
        )
        .map(|r| r.to_string());
    }
    if name == "desktop_audio_loopback" && result["running"] == true {
        // A one-shot CLI process cannot leave a process-local worker alive after exit:
        // complete the requested duration or stay alive until SIGINT/SIGTERM/Ctrl-C,
        // finalize the WAV on disk, and return the truthful final capture report.
        let label = result["label"]
            .as_str()
            .ok_or("Missing desktop audio session label")?;
        return disc_library::desktop_audio_loopback::wait_for_console(label)
            .map(|r| r.to_string());
    }
    if watch_start {
        println!("{result}");
        std::io::Write::flush(&mut std::io::stdout()).map_err(|e| e.to_string())?;
        return crate::render::watch_console();
    }
    if dlna_start && matches!(result["status"].as_str(), Some("running" | "degraded")) {
        // A one-shot CLI process holds the media server alive until a stop
        // reaches it, without blocking GUI or MCP in-process operations.
        // Emit the start report immediately so callers observe readiness
        // and any scoped SSDP failure while the server is running.
        println!("{result}");
        std::io::Write::flush(&mut std::io::stdout()).map_err(|e| e.to_string())?;
        if let Some(error) = result["ssdp_error"].as_str() {
            eprintln!("{error}");
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
        crate::dlna::wait_for_stop();
        return Ok(String::new());
    }
    Ok(result.to_string())
}

#[inline(never)]
fn cli_studio(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let method = arg(3)?;
    if !matches!(
        method,
        "studio_status"
            | "studio_events"
            | "scene_new"
            | "scene_switch"
            | "studio_transition"
            | "studio_transition_override"
            | "studio_transition_frame"
            | "source_switch"
            | "audio_gain"
            | "audio_mute"
            | "audio_solo"
            | "audio_balance"
            | "audio_mono_downmix"
            | "audio_sync_offset"
            | "audio_source_mix"
            | "capture_start"
            | "capture_stop"
            | "live_highlight_clips"
            | "capture_pause"
            | "capture_resume"
            | "studio_camera"
            | "studio_hotkey"
            | "stream_start"
            | "stream_stop"
            | "scene_collections"
            | "settings_get"
            | "settings_set"
            | "replay_save"
            | "tray_replay"
            | "hotkey_macros"
            | "encode_profile"
            | "playbook_run"
            | "playbook_list"
            | "hotkey_profile_load"
            | "macro_run"
            | "scene_observe"
            | "organizer_scan"
            | "radio_catalog"
            | "organizer_organize"
            | "organizer_undo"
            | "organizer_ingest"
            | "render_queue"
            | "dvd_nav"
            | "dvd_remote"
            | "photo_slideshow"
            | "network_delivery"
            | "memory_budget"
            | "output_projector"
            | "library_catalog"
            | "layout_scaling"
            | "preview_viewport"
            | "autopilot"
            | "watch_state"
            | "media_version_grouping"
            | "vhs_calibration"
            | "vhs_restore"
            | "guided_start"
            | "legacy_intake"
            | "restore_presets"
            | "color_scopes"
            | "radio_podcast"
            | "clip_color_match"
            | "timecode_slate"
            | "streaming_outputs"
            | "disc_mastering"
            | "video_stabilizer"
            | "broadcast_capture"
            | "library_export"
            | "conversion_profiles"
            | "sdi_input"
    ) {
        return Err("Unknown studio action".into());
    }
    let arguments: serde_json::Value =
        serde_json::from_str(a.get(4).map_or("{}", String::as_str)).map_err(|e| e.to_string())?;
    if !arguments.is_object() {
        return Err("Studio arguments must be an object".into());
    }
    let client = crate::net::Client::load(Path::new(arg(2)?))?;
    client.rpc("initialize", serde_json::json!({"protocolVersion":crate::net::VERSION,"capabilities":{},"clientInfo":{"name":"Studio","version":crate::net::VERSION}}))?;
    client.rpc("notifications/initialized", serde_json::json!({}))?;
    client.call(method, arguments).map(|v| v.to_string())
}

#[inline(never)]
fn cli_vsr_status() -> R<String> {
    let report = disc_os_ffi::compute::probe();
    let profile = disc_os_ffi::compute::hardware_profile_from(&report);
    let pro = crate::temporal_vsr::ProTuning::load_active();
    let weights = pro
        .weights_path
        .clone()
        .or_else(|| crate::planner::dvd_model_weights().ok());
    let detected = weights
        .as_deref()
        .and_then(|p| crate::vsr_engine::detect_safetensors_architecture(p).ok());
    let disc_arch = crate::vsr_engine::resolve_architecture(
        pro.vsr_architecture,
        pro.quality_intent,
        &profile,
        detected,
        false,
    );
    let live_arch = crate::vsr_engine::resolve_architecture(
        pro.vsr_architecture,
        pro.quality_intent,
        &profile,
        detected,
        true,
    );
    serde_json::to_string_pretty(&serde_json::json!({
        "hardware": profile.summary(),
        "has_npu": profile.has_npu,
        "gpu_count": profile.gpu_count,
        "has_discrete_gpu": profile.has_discrete_gpu(),
        "has_high_vram_gpu": profile.has_high_vram_gpu(),
        "effective_gpu_memory_gib": profile.effective_gpu_memory_bytes() / (1u64 << 30),
        "quality_intent": pro.quality_intent.key(),
        "requested_architecture": pro.vsr_architecture.key(),
        "resolved_disc_file_architecture": disc_arch.key(),
        "resolved_disc_file_label": disc_arch.label(),
        "resolved_live_capture_architecture": live_arch.key(),
        "resolved_live_capture_label": live_arch.label(),
        "live_capture_vsr_enabled": pro.capture_live_vsr,
        "live_capture_latency_budget_ms": pro.capture_latency_budget_ms,
        "diffusion_kv_window": pro.diffusion_kv_window,
        "frequency_lock": pro.frequency_lock,
        "detected_weights_path": weights.as_ref().map(|p| p.display().to_string()),
        "detected_weights_architecture": detected.map(|a| a.key()),
        "supported_architectures": ["srvgg", "recurrent_npu", "deformable_mamba", "streaming_diffusion"]
    }))
    .map_err(|e| e.to_string())
}

#[inline(never)]
fn cli_moved_media(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let key = match arg(1)? {
        "--moved-media-status" => "moved_media_status",
        "--moved-media-scan" => "moved_media_scan",
        "--moved-media-relink" => "moved_media_relink",
        "--moved-media-retry" => "moved_media_retry",
        "--moved-media-skip" => "moved_media_skip",
        _ => "moved_media_remove",
    };
    let mut args = serde_json::Map::new();
    match key {
        "moved_media_status" | "moved_media_scan" => {}
        "moved_media_relink" => {
            args.insert("id".into(), serde_json::json!(arg(2)?));
            args.insert("path".into(), serde_json::json!(arg(3)?));
            if a.iter().any(|v| v == "--force") {
                args.insert("force".into(), serde_json::json!(true));
            }
        }
        "moved_media_remove" => {
            args.insert("id".into(), serde_json::json!(arg(2)?));
            if a.iter().any(|v| v == "--delete-file") {
                args.insert("delete_file".into(), serde_json::json!(true));
            }
        }
        _ => {
            args.insert("id".into(), serde_json::json!(arg(2)?));
        }
    }
    crate::moved_media::dispatch(&Config::load(), key, &serde_json::Value::Object(args))
        .map(|value| value.to_string())
}

#[inline(never)]
fn cli_retry_disc(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let mut j = history()
        .into_iter()
        .find(|j| {
            j.id == arg(2).unwrap_or("")
                && matches!(
                    j.phase.as_str(),
                    "Attention" | "Needs selection" | "Stopped"
                )
        })
        .ok_or("Select a stopped disc job")?;
    let cfg = Config::load();
    cfg.validate()?;
    if !cfg.queen
        || !j
            .drive
            .as_ref()
            .is_some_and(|d| d.kind == "DVD" && !d.key.is_empty() && drives().contains(d))
    {
        return Err("Insert the original DVD in the AI DVD mode".into());
    }
    j.trigger = "retry";
    let (tx, rx) = mpsc::channel();
    j.spawn(tx, cfg, true);
    let mut last = None;
    for x in rx {
        eprintln!("{} {:.0}% {}", x.phase, x.pct * 100., x.note);
        last = Some(x)
    }
    let end = last.ok_or("Missing job")?;
    if end.phase == "Saved" {
        Ok(end.saved.display().to_string())
    } else {
        Err(end.note)
    }
}

#[inline(never)]
fn cli_library_scan(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let use_guided = a.iter().any(|v| v == "--guided");
    let use_q = use_guided || a.iter().any(|v| v == "--queen");
    if use_q {
        crate::overrides::set_cli_override(
            "library_scan_queen",
            if use_guided {
                "--library-scan --guided"
            } else {
                "--library-scan --queen"
            },
            "true",
        );
    }
    let s = crate::library::Settings::load(&std::path::absolute(arg(2)?).msg()?);
    let plan = crate::library::scan(
        &s,
        None,
        use_q || crate::overrides::resolve_library_scan_queen(&Config::load().extra).value,
    )?;
    Ok(serde_json::json!({"root":s.movies,"network":s.network,"tv":s.tv,"files":plan.count,"catalog_entries":plan.catalog_entries,"duplicate_groups":plan.duplicates.iter().map(|d|serde_json::json!({"key":d.key,"title":d.title,"keeper":d.keeper,"copies":d.copies})).collect::<Vec<_>>(),"issues":plan.issues,"moves":plan.changes.iter().map(|m|serde_json::json!({"from":m.from,"to":m.to,"queen":m.ai})).collect::<Vec<_>>()}).to_string())
}

#[inline(never)]
fn cli_resync_commands(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    match arg(1)? {
        "--set-title" => {
            let p = Path::new(arg(2)?);
            let new_title = arg(3)?;
            let prev = crate::media_pipeline::mp4::read_mp4_title(p).ok().flatten();
            crate::media_pipeline::mp4::set_mp4_title(p, new_title)?;
            let verified = crate::media_pipeline::mp4::read_mp4_title(p)?;
            Ok(serde_json::json!({
                "path": p.display().to_string(),
                "previous_title": prev,
                "title": verified,
            })
            .to_string())
        }
        "--check-sync" => {
            let p = std::path::absolute(arg(2)?).msg()?;
            let diag = crate::media_pipeline::audio_sync::analyze_mp4_sync(&p)?;
            if let Some(ri) = a.iter().position(|s| s == "--reference") {
                let rpath = std::path::absolute(arg(ri + 1)?).msg()?;
                let est =
                    crate::media_pipeline::audio_sync::estimate_sync_against_reference(&p, &rpath)?;
                Ok(serde_json::json!({
                    "diagnostic": diag.to_json(),
                    "reference_estimate": est.to_json(),
                })
                .to_string())
            } else {
                Ok(diag.to_json().to_string())
            }
        }
        "--resync-audio" => {
            let src = std::path::absolute(arg(2)?).msg()?;
            let offset_ms = arg(3)?
                .parse::<i64>()
                .map_err(|_| "Invalid offset_ms (use signed milliseconds, e.g. +250 or -180)")?;
            let mut opts = crate::media_pipeline::audio_sync::ResyncOptions {
                offset_ms,
                ..Default::default()
            };
            if let Some(si) = a.iter().position(|s| s == "--speed") {
                opts.video_speed_ratio = arg(si + 1)?
                    .parse::<f64>()
                    .map_err(|_| "Invalid --speed ratio (e.g. 1.001)")?;
            }
            if let Some(ti) = a.iter().position(|s| s == "--track") {
                let track_1 = arg(ti + 1)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --track index (starts at 1)")?;
                opts.audio_track = Some(track_1.checked_sub(1).ok_or("--track starts at 1")?);
            }
            let out = if let Some(oi) = a.iter().position(|s| s == "--out") {
                std::path::absolute(arg(oi + 1)?).msg()?
            } else {
                src.clone()
            };
            let rep =
                crate::media_pipeline::audio_sync::resync_mp4_audio(&src, &out, &opts, |_| Ok(()))?;
            Ok(rep.to_json().to_string())
        }
        _ => {
            let src = std::path::absolute(arg(2)?).msg()?;
            let ri = a
                .iter()
                .position(|s| s == "--reference")
                .ok_or("Missing --reference <ref.mp4|ref.mpg|ref.ac3|ref.wav>")?;
            let rpath = std::path::absolute(arg(ri + 1)?).msg()?;
            let dry_run = a.iter().any(|s| s == "--dry-run");
            let out = if let Some(oi) = a.iter().position(|s| s == "--out") {
                std::path::absolute(arg(oi + 1)?).msg()?
            } else {
                src.clone()
            };
            let (est, rep) = crate::media_pipeline::audio_sync::auto_resync_mp4_from_reference(
                &src,
                &rpath,
                &out,
                !dry_run,
                |_| Ok(()),
            )?;
            Ok(serde_json::json!({
                "estimate": est.to_json(),
                "applied": rep.as_ref().map(|r| r.to_json()),
            })
            .to_string())
        }
    }
}

#[inline(never)]
fn cli_queen_dvd(a: &[String], guided_dvd: bool) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let src = std::path::absolute(arg(2)?).msg()?;
    let mut cfg = Config::load();
    cfg.dest = std::path::absolute(arg(3)?).msg()?.display().to_string();
    crate::overrides::set_cli_override(
        "queen_dvd_source",
        if guided_dvd {
            "--guided-dvd"
        } else {
            "--queen-dvd"
        },
        &src.display().to_string(),
    );
    cfg.queen = true;
    if a.iter().any(|s| s == "--cpu") {
        cfg.hw = false;
        crate::overrides::set_cli_override("force_software", "--cpu", "true");
    }
    cfg.remote = false;
    cfg.detail = false;
    cfg.height = if a.iter().any(|x| x == "--4k") {
        2160
    } else {
        1080
    };
    if a.iter().any(|s| s == "--no-eject") {
        cfg.eject = false;
    }
    cfg.quality.cli(a)?;
    let drive = drives()
        .into_iter()
        .find(|d| d.root == src && d.kind == "DVD")
        .ok_or("Choose a mounted DVD drive")?;
    let mut j = Job::new(src, Some(drive));
    if a.iter().any(|s| s == "--menu") {
        j.manual.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if a.iter().any(|s| s == "--overwrite") {
        j.duplicate_resolution = crate::queue::DuplicateResolution::ReplaceExisting;
    } else if a.iter().any(|s| s == "--side-by-side") {
        j.duplicate_resolution = crate::queue::DuplicateResolution::SaveSideBySide;
    }
    if let Some(title) = a.get(4).filter(|v| !v.starts_with("--")) {
        j.name = clean(title)
    }
    let (tx, rx) = mpsc::channel();
    j.spawn(tx, cfg, false);
    let mut last = None;
    for x in rx {
        eprintln!("{} {:.0}% {}", x.phase, x.pct * 100., x.note);
        last = Some(x)
    }
    let end = last.ok_or("Missing DVD job")?;
    if end.phase == "Saved" {
        Ok(end.saved.display().to_string())
    } else {
        Err(end.note)
    }
}

#[inline(never)]
fn cli_convert(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    crate::engine_cli::sync_memory_budget_settings()?;
    let src = std::path::absolute(arg(2)?).msg()?;
    let dst = std::path::absolute(arg(3)?).msg()?;
    const PROFILE_FLAGS: [&str; 27] = [
        "--profile",
        "--overrides",
        "--markers",
        "--reference",
        "--start-frame",
        "--workers",
        "--codec",
        "--container",
        "--rate-control",
        "--target-kbps",
        "--max-kbps",
        "--buffer-size-kbps",
        "--multipass",
        "--quantizer",
        "--keyframe-interval",
        "--cfr",
        "--drop-frame",
        "--sidecars",
        "--detect-scenes",
        "--scene-threshold",
        "--audio-codec",
        "--audio-bit-depth",
        "--audio-bitrate-kbps",
        "--audio-sample-rate",
        "--audio-offset-ms",
        "--drift-ppm",
        "--stems",
    ];
    if a[4..].iter().any(|v| PROFILE_FLAGS.contains(&v.as_str())) {
        let mut request = serde_json::json!({"action":"apply","source":src,"output":dst});
        let mut cli_overrides = serde_json::Map::new();
        for pair in a[4..].chunks(2) {
            let key = pair[0]
                .strip_prefix("--")
                .ok_or("Expected a profile option")?;
            let value = pair
                .get(1)
                .ok_or_else(|| format!("Missing value for --{key}"))?;
            let norm = key.replace('-', "_");
            match norm.as_str() {
                "profile" | "reference" => {
                    if request.get(&norm).is_some() {
                        return Err(format!("Duplicate --{key}"));
                    }
                    request[norm] = serde_json::json!(value);
                }
                "start_frame" | "workers" => {
                    if request.get(&norm).is_some() {
                        return Err(format!("Duplicate --{key}"));
                    }
                    let n = value
                        .parse::<u64>()
                        .map_err(|_| format!("--{key}: expected whole number"))?;
                    request[norm] = serde_json::json!(n);
                }
                "markers" => {
                    if request.get("markers").is_some() {
                        return Err("Duplicate --markers".into());
                    }
                    crate::engine_cli::reject_duplicate_json_keys(value)?;
                    request["markers"] =
                        serde_json::from_str(value).map_err(|e| format!("--markers: {e}"))?;
                }
                "overrides" => {
                    if request.get("overrides").is_some() {
                        return Err("Duplicate --overrides".into());
                    }
                    crate::engine_cli::reject_duplicate_json_keys(value)?;
                    request["overrides"] =
                        serde_json::from_str(value).map_err(|e| format!("--overrides: {e}"))?;
                }
                "codec" | "container" | "rate_control" | "multipass" | "audio_codec" => {
                    if cli_overrides.contains_key(&norm) {
                        return Err(format!("Duplicate --{key}"));
                    }
                    let v = if norm == "multipass" && value.eq_ignore_ascii_case("auto") {
                        serde_json::Value::Null
                    } else {
                        serde_json::json!(value)
                    };
                    cli_overrides.insert(norm, v);
                }
                "target_kbps" | "max_kbps" | "buffer_size_kbps" | "quantizer"
                | "keyframe_interval" | "scene_threshold" | "audio_bit_depth"
                | "audio_bitrate_kbps" | "audio_sample_rate" => {
                    if cli_overrides.contains_key(&norm) {
                        return Err(format!("Duplicate --{key}"));
                    }
                    let n = value
                        .parse::<u64>()
                        .map_err(|_| format!("--{key}: expected whole number"))?;
                    cli_overrides.insert(norm, serde_json::json!(n));
                }
                "audio_offset_ms" | "drift_ppm" => {
                    if cli_overrides.contains_key(&norm) {
                        return Err(format!("Duplicate --{key}"));
                    }
                    let n = value
                        .parse::<i64>()
                        .map_err(|_| format!("--{key}: expected integer"))?;
                    cli_overrides.insert(norm, serde_json::json!(n));
                }
                "drop_frame" => {
                    if cli_overrides.contains_key(&norm) {
                        return Err("Duplicate --drop-frame".into());
                    }
                    let v = match value.to_ascii_lowercase().as_str() {
                        "auto" | "null" => serde_json::Value::Null,
                        "true" | "1" | "yes" => serde_json::json!(true),
                        "false" | "0" | "no" => serde_json::json!(false),
                        _ => return Err("--drop-frame: expected auto, true, or false".into()),
                    };
                    cli_overrides.insert(norm, v);
                }
                "sidecars" | "detect_scenes" => {
                    if cli_overrides.contains_key(&norm) {
                        return Err(format!("Duplicate --{key}"));
                    }
                    let b = match value.to_ascii_lowercase().as_str() {
                        "true" | "1" | "yes" => true,
                        "false" | "0" | "no" => false,
                        _ => return Err(format!("--{key}: expected true or false")),
                    };
                    cli_overrides.insert(norm, serde_json::json!(b));
                }
                "cfr" => {
                    if cli_overrides.contains_key("cfr") {
                        return Err("Duplicate --cfr".into());
                    }
                    let v = if value.eq_ignore_ascii_case("auto")
                        || value.eq_ignore_ascii_case("null")
                    {
                        serde_json::Value::Null
                    } else {
                        let (n, d) = value.split_once('/').unwrap_or((value, "1"));
                        let num = n
                            .trim()
                            .parse::<u32>()
                            .map_err(|_| "--cfr: invalid numerator")?;
                        let den = d
                            .trim()
                            .parse::<u32>()
                            .map_err(|_| "--cfr: invalid denominator")?;
                        serde_json::json!([num, den])
                    };
                    cli_overrides.insert("cfr".into(), v);
                }
                "stems" => {
                    if cli_overrides.contains_key("stems") {
                        return Err("Duplicate --stems".into());
                    }
                    crate::engine_cli::reject_duplicate_json_keys(value)?;
                    let parsed: serde_json::Value =
                        serde_json::from_str(value).map_err(|e| format!("--stems: {e}"))?;
                    cli_overrides.insert("stems".into(), parsed);
                }
                _ => return Err(format!("Unknown profile option --{key}")),
            }
        }
        if !cli_overrides.is_empty() {
            let map = request
                .as_object_mut()
                .unwrap()
                .entry("overrides")
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
                .as_object_mut()
                .ok_or("--overrides must be a JSON object")?;
            for (k, v) in cli_overrides {
                if map.contains_key(&k) {
                    return Err(format!("Duplicate profile override {k}"));
                }
                map.insert(k, v);
            }
        }
        return crate::engine_cli::operation("conversion_profiles", &request.to_string())
            .map(|v| v.to_string());
    }
    let mut req = crate::file_convert::ConvertRequest::new(src.clone(), dst.clone());
    req.lossless = a.iter().any(|s| s == "--lossless");
    req.detail = a.iter().any(|s| s == "--detail");
    req.allow_downscale = a.iter().any(|s| s == "--allow-downscale");
    if let Some(i) = a.iter().position(|s| s == "--height") {
        req.height = arg(i + 1)?
            .parse::<u32>()
            .map_err(|_| "Invalid --height value")?;
    }
    if let Some(i) = a.iter().position(|s| s == "--upscale-mode") {
        req.upscale_mode = Some(arg(i + 1)?.to_owned());
    }
    if let Some(i) = a.iter().position(|s| s == "--bit-depth") {
        let bits = arg(i + 1)?
            .parse::<u16>()
            .map_err(|_| "Invalid --bit-depth value (use 16 or 24)")?;
        if bits != 16 && bits != 24 {
            return Err("--bit-depth must be 16 or 24".into());
        }
        req.bit_depth = bits;
    }
    if let Some(i) = a.iter().position(|s| s == "--audio-bitrate") {
        req.audio_bitrate_kbps = arg(i + 1)?
            .parse::<u32>()
            .map_err(|_| "Invalid --audio-bitrate value")?;
    }
    if let Some(i) = a.iter().position(|s| s == "--audio-track") {
        let track_1 = arg(i + 1)?
            .parse::<usize>()
            .map_err(|_| "Invalid --audio-track value (start at 1)")?;
        req.audio_track = Some(track_1.checked_sub(1).ok_or("--audio-track starts at 1")?);
    }
    if let Some(i) = a.iter().position(|s| s == "--loudness") {
        let val = arg(i + 1)?;
        if !val.eq_ignore_ascii_case("off") {
            req.loudness_lufs = Some(
                val.parse::<f64>()
                    .map_err(|_| "Invalid --loudness LUFS value (e.g. -16, -23, or off)")?,
            );
        }
    }
    if let Some(i) = a.iter().position(|s| s == "--audio-restore") {
        req.audio_restore = crate::file_convert::AudioRestorePreset::parse(arg(i + 1)?)?;
    }
    req.split_chapters = a.iter().any(|s| s == "--split-chapters");
    if let Some(i) = a.iter().position(|s| s == "--title") {
        req.tags.title = arg(i + 1)?.to_owned();
    }
    if let Some(i) = a.iter().position(|s| s == "--artist") {
        req.tags.artist = arg(i + 1)?.to_owned();
    }
    if let Some(i) = a.iter().position(|s| s == "--album") {
        req.tags.album = arg(i + 1)?.to_owned();
    }
    if let Some(i) = a.iter().position(|s| s == "--year") {
        req.tags.year = arg(i + 1)?.to_owned();
    }
    req.quality.cli(a)?;
    if src.is_dir() {
        let fmt_str = a
            .iter()
            .position(|s| s == "--format")
            .map(|i| arg(i + 1))
            .transpose()?
            .unwrap_or("mkv");
        let fmt = crate::file_convert::TargetFormat::from_ext(fmt_str)?;
        let report = crate::file_convert::convert_batch(&src, &dst, fmt, &req, |f, msg| {
            eprintln!("Converting {:.0}%  {msg}", f * 100.0);
            Ok(())
        })?;
        Ok(serde_json::json!({
            "converted": report.converted,
            "parallel_files": report.parallel_files,
            "resource_mode": req.resources.mode.key(),
            "failed": report.failed,
            "outputs": report.outputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "errors": report.errors,
        })
        .to_string())
    } else {
        let (summary, resources) = crate::file_convert::convert_measured(&req, |f| {
            eprintln!("Converting {:.0}%", f * 100.0);
            Ok(())
        })?;
        eprintln!("Conversion resources {resources}");
        Ok(summary)
    }
}

#[inline(never)]
fn cli_import(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let src = std::path::absolute(arg(2)?).msg()?;
    let dest = std::path::absolute(arg(3)?).msg()?;
    let mut cfg = Config::load();
    cfg.dest = dest.display().to_string();
    cfg.height = match a.get(4).map(String::as_str) {
        Some("2160") => 2160,
        Some("source") => 0,
        _ => 1080,
    };
    cfg.eject = false;
    cfg.queen = false;
    cfg.hw = !a.iter().any(|s| s == "--cpu");
    cfg.detail = a.iter().any(|s| s == "--detail");
    cfg.quality.cli(a)?;
    cfg.remote = false;
    if let Some(i) = a.iter().position(|s| s == "--exchange") {
        cfg.remote = true;
        cfg.ai = arg(i + 1)?.to_owned()
    }
    let mut j = Job::new(src, None);
    if let Some(i) = a.iter().position(|s| s == "--name") {
        j.name = arg(i + 1)?.to_owned()
    }
    let approve = if let Some(i) = a.iter().position(|s| s == "--title") {
        j.pick = arg(i + 1)?
            .parse::<usize>()
            .map_err(|_| "Invalid title number")?
            .checked_sub(1)
            .ok_or("Start from title 1")?;
        true
    } else {
        false
    };
    let (tx, rx) = mpsc::channel();
    j.spawn(tx, cfg, approve);
    let mut last = None;
    for x in rx {
        last = Some(x)
    }
    let r = last.ok_or("The worker was interrupted")?;
    if r.phase == "Saved" {
        Ok(format!("{}   {}", r.saved.display(), r.note))
    } else {
        Err(format!("{}   {}", r.phase, r.note))
    }
}

#[inline(never)]
fn cli_capture_basic(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let out_dir = std::path::absolute(arg(2)?).msg()?;
    let secs = capture_test_duration(a.get(3).map(String::as_str))?;
    let mut settings = crate::screen_capture::config::EngineSettings::load();
    let cfg = Config::load();
    let runtime_reg = crate::engine_cli::runtime_settings()?;
    crate::screen_capture::settings::promote_extra(&mut settings, &cfg.extra);
    crate::screen_capture::settings::apply_studio(&mut settings, &runtime_reg)?;
    crate::screen_capture::settings::apply_overrides(&mut settings);
    settings.validate()?;
    let handle = crate::screen_capture::engine::start_capture(
        crate::screen_capture::engine::EngineMode::Standard,
        &settings,
        &out_dir,
        "basic",
    )?;
    std::thread::sleep(std::time::Duration::from_secs(secs));
    let summary = handle.stop()?;
    Ok(format!(
        "Captured {} (mode=basic, container={}, {} frames, {}ms, backend={})",
        summary.output.display(),
        settings.basic.container,
        summary.frames,
        summary.duration_ms,
        summary.backend
    ))
}

#[inline(never)]
fn cli_capture_test(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let raw_out = std::path::absolute(arg(2)?).msg()?;
    let secs = capture_test_duration(a.get(3).map(String::as_str))?;
    // The proof records with the runtime settings the product really
    // resolves with: the persisted GUI choices, unified studio.json
    // selection/region/DPI framing, then the command line and the
    // environment over them - all uncapped.
    let mut settings = crate::screen_capture::config::EngineSettings::load();
    let cfg = Config::load();
    let runtime_reg = crate::engine_cli::runtime_settings()?;
    let cap_select = crate::capture_select::load_capture_settings(&runtime_reg)?;
    crate::screen_capture::settings::promote_extra(&mut settings, &cfg.extra);
    crate::screen_capture::settings::apply_studio(&mut settings, &runtime_reg)?;
    crate::screen_capture::settings::apply_overrides(&mut settings);
    // Validate output extension against the resolved container before device
    // discovery so unsupported extensions (e.g. `.wmv`) or container/extension
    // mismatches are refused cleanly without spoofing.
    let ext_str = raw_out
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let explicit_cli_container = crate::overrides::get_cli_override("capture_container").is_some()
        || std::env::var("DISC_CAPTURE_CONTAINER")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
    let resolved_container = if explicit_cli_container || settings.basic.container != "mp4" {
        crate::container_recording::RecordingContainer::parse(&settings.basic.container)
            .ok_or_else(|| format!("Unsupported container {:?}", settings.basic.container))?
    } else if !ext_str.is_empty() && ext_str != "mp4" {
        if let Some(parsed) = crate::container_recording::RecordingContainer::parse(&ext_str) {
            settings.basic.container = parsed.key().to_owned();
            parsed
        } else {
            crate::container_recording::RecordingContainer::Mp4
        }
    } else {
        crate::container_recording::RecordingContainer::Mp4
    };
    if ext_str != resolved_container.extension() {
        return Err(format!(
            "Capture output must use the .{} extension",
            resolved_container.extension()
        ));
    }
    settings.validate()?;
    let sources = crate::capture::list_sources();
    let displays = crate::capture_select::list_displays();
    let src = crate::capture::resolve_source_for_selection(&sources, &cap_select.source, &displays)
        .ok_or("No capture source")?;
    let out = raw_out;
    let video = crate::screen_capture::settings::video_settings(
        &settings,
        crate::screen_capture::engine::EngineMode::Standard,
        0,
        0,
        disc_os_ffi::encode_settings::EncodePixelFormat::Nv12,
    );
    let audio = crate::screen_capture::settings::audio_tracks(
        &settings,
        crate::screen_capture::engine::EngineMode::Standard,
    );
    let cfr = !settings.basic.timing.trim().eq_ignore_ascii_case("vfr");
    let handle = crate::capture::start_capture_with_container(
        &src,
        out,
        video,
        audio,
        cfr,
        resolved_container,
        Some(&runtime_reg),
    )?;
    std::thread::sleep(std::time::Duration::from_secs(secs));
    let summary = handle.stop()?;
    let copy = if runtime_reg.get_bool("capture.clean_copy").unwrap_or(false) {
        match crate::ad_breaks::capture_copy(&summary.output) {
            Ok(value) => format!("\nClean copy: {value}"),
            Err(error) => format!("\nClean copy failed: {error}"),
        }
    } else {
        String::new()
    };
    if matches!(
        resolved_container,
        crate::container_recording::RecordingContainer::Mp4
            | crate::container_recording::RecordingContainer::HybridMp4
            | crate::container_recording::RecordingContainer::QuickTime
    ) {
        let probe = crate::mp4_mux::probe_mp4(&summary.output)?;
        Ok(format!(
            "Captured {} (container={}, {} frames, {}ms, backend={}, moov={}, mdat={}, tracks={}){copy}",
            summary.output.display(),
            resolved_container.key(),
            summary.frames,
            summary.duration_ms,
            summary.backend,
            probe.has_moov,
            probe.has_mdat,
            probe.tracks.len()
        ))
    } else {
        let bytes = fs::metadata(&summary.output).map(|m| m.len()).unwrap_or(0);
        Ok(format!(
            "Captured {} (container={}, {} frames, {}ms, bytes={}, backend={}){copy}",
            summary.output.display(),
            resolved_container.key(),
            summary.frames,
            summary.duration_ms,
            bytes,
            summary.backend
        ))
    }
}

#[inline(never)]
fn cli_upscale(a: &[String]) -> R<String> {
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let cfg = Config::load();
    let ex = &cfg.extra;
    let input = std::path::absolute(arg(2)?).msg()?;
    let output = std::path::absolute(arg(3)?).msg()?;
    let (sw, sh) = crate::upscale_rust::parse_size(arg(4)?)?;
    let (ow, oh) = crate::upscale_rust::parse_size(arg(5)?)?;
    let plan = crate::upscale_rust::Plan::validate(sw, sh, ow, oh)?;
    let mut backend = crate::overrides::resolve_upscale_ai_backend(ex).value;
    let mut denoise = crate::overrides::resolve_upscale_denoise(ex).value;
    let mut sharpen = crate::overrides::resolve_upscale_sharpen(ex).value;
    if let Some(i) = a.iter().position(|s| s == "--grain-mode") {
        let mode = crate::denoise_grain::Mode::parse(arg(i + 1)?)?;
        crate::overrides::set_cli_override("denoise_grain_mode", "--grain-mode", mode.label());
    }
    if let Some(i) = a.iter().position(|s| s == "--upscale-mode") {
        let mode = arg(i + 1)?;
        crate::overrides::set_cli_override("upscale_mode", "--upscale-mode", mode);
    }
    if let Some(i) = a.iter().position(|s| s == "--backend") {
        backend = arg(i + 1)?.to_owned()
    }
    for s in a.iter() {
        match s.as_str() {
            "--denoise" => denoise = true,
            "--no-denoise" => denoise = false,
            "--sharpen" => sharpen = true,
            "--no-sharpen" => sharpen = false,
            _ => {}
        }
    }
    let weights = if let Some(i) = a.iter().position(|s| s == "--weights") {
        explicit_weights(arg(i + 1)?)?
    } else {
        std::path::PathBuf::from(crate::overrides::resolve_node_weights(ex).value)
    };
    crate::upscale_rust::run_file(
        &input,
        &output,
        plan,
        &backend,
        Some(&weights),
        denoise,
        sharpen,
    )
}

#[inline(never)]
fn cli_pipeline(a: &[String]) -> R<String> {
    use crate::unified_pipeline as pipeline;
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    let source = std::path::absolute(arg(2)?).msg()?;
    let output = std::path::absolute(arg(3)?).msg()?;
    let wanted = a
        .get(4)
        .map(String::as_str)
        .filter(|v| !v.starts_with("--"))
        .unwrap_or("living-room-1080p");
    let profile = crate::delivery_profiles::PlaybackProfile::from_id(wanted)
        .ok_or("Unknown delivery profile")?;
    let mut request = pipeline::Request::new(&source, &output, profile);
    let steps = crate::planner::pipeline_steps(
        a.iter()
            .position(|s| s == "--steps")
            .map(|i| arg(i + 1))
            .transpose()?,
    )?;
    let _edited = if steps.as_array().is_some_and(|s| !s.is_empty()) {
        let intermediate = pipeline::Intermediate::new(&output)?;
        request.source = intermediate.path("mp4");
        pipeline::studio(&source, &request.source, &steps)?;
        if crate::media_pipeline::mp4::read_tracks(&request.source)?
            .iter()
            .any(|t| t.handler == *b"soun")
        {
            request.soundtrack = pipeline::SoundtrackSource::FromSource;
        }
        Some(intermediate)
    } else {
        None
    };
    request.hardware = !a.iter().any(|s| s == "--cpu");
    let studio = crate::engine_cli::runtime_settings()?;
    crate::engine_cli::sync_memory_budget_settings()?;
    crate::engine_cli::sync_hardware_decode_settings()?;
    request.denoise = crate::engine_cli::picture_option(&studio, a, "denoise")?;
    request.sharpen = crate::engine_cli::picture_option(&studio, a, "sharpen")?;
    let has_perf = a.iter().any(|s| s == "--performance");
    let has_std = a.iter().any(|s| s == "--standard");
    if has_perf && has_std {
        return Err("Conflicting memory budget flags: --performance and --standard".into());
    }
    request.resources = if has_perf {
        if let Some((flag, mode)) = crate::overrides::get_cli_override("memory_budget_mode") {
            if mode != "performance" {
                return Err(format!(
                    "Conflicting memory budget flags: --performance and {flag}"
                ));
            }
        }
        crate::memory_budget::ResourceMode::Performance
    } else if has_std {
        if let Some((flag, mode)) = crate::overrides::get_cli_override("memory_budget_mode") {
            if mode != "standard" {
                return Err(format!(
                    "Conflicting memory budget flags: --standard and {flag}"
                ));
            }
        }
        crate::memory_budget::ResourceMode::Standard
    } else {
        crate::memory_budget::shared_config().mode
    };
    request.quality = if a.iter().any(|s| s == "--maximum") {
        crate::hw_encoder_tuning::RateStep::Maximum
    } else if a.iter().any(|s| s == "--high") {
        crate::hw_encoder_tuning::RateStep::High
    } else {
        crate::hw_encoder_tuning::RateStep::Standard
    };
    if let Some(i) = a.iter().position(|s| s == "--loudness") {
        request.loudness = arg(i + 1)?.parse().map_err(|_| "Invalid loudness")?;
        request.audio_adjustment_explicit = true;
    }
    if let Some(i) = a.iter().position(|s| s == "--soundtrack") {
        let value = arg(i + 1)?;
        request.soundtrack = if value.eq_ignore_ascii_case("source") {
            pipeline::SoundtrackSource::FromSource
        } else {
            pipeline::SoundtrackSource::Wave(std::path::absolute(value).msg()?)
        };
    }
    if let Some(i) = a.iter().position(|s| s == "--backend") {
        request.picture = pipeline::PictureRoute::Backend(arg(i + 1)?.to_owned());
    }
    if let Some(i) = a.iter().position(|s| s == "--weights") {
        request.picture = pipeline::PictureRoute::Weights(explicit_weights(arg(i + 1)?)?);
    }
    let outcome = pipeline::run(&request, &mut |p: &pipeline::Progress| {
        eprintln!("{} {}/{} {}", p.stage.label(), p.done, p.total, p.note)
    });
    disc_library::job_notifications::conversion(&source, &outcome);
    let report = outcome?;
    Ok(serde_json::json!({
        "output":output.display().to_string(),
        "profile":report.plan.profile.id(),
        "width":report.plan.width,
        "height":report.plan.height,
        "pictures":report.pictures,
        "video_bytes":report.video_bytes,
        "audio_bytes":report.audio_bytes,
        "encoded_audio_preserved":report.encoded_audio_preserved,
        "route":format!("{:?}",report.route),
        "picture_route":request.picture.label(),
        "container_tracks":report.container.tracks.len(),
        "engine":report.engine,
        "encoder":report.encoder,
        "loudness":report.mastering.as_ref().and_then(|m|m.after.integrated),
        "gain_db":report.mastering.as_ref().map(|m|m.gain),
        "resident_system":report.resident_system,
        "headroom_system":report.headroom_system,
        "ceiling_system":report.ceiling_system,
        "metadata_clean":report.metadata_clean,
        "quality":report.quality.as_ref().map(|guard|serde_json::json!({
            "target":{"psnr_db":guard.target.psnr_db,"ssim":guard.target.ssim,
                      "banding":guard.target.banding,"distortion":guard.target.distortion},
            "psnr_db":guard.measurement.psnr_db,
            "ssim":guard.measurement.ssim,
            "banding":guard.measurement.banding,
            "distortion":guard.measurement.distortion,
            "meets":guard.meets,
            "shortfalls":guard.shortfalls,
        })),
        "recipe_history":report.history.as_ref().map(|history|serde_json::json!({
            "warm_start_height":history.warm_start.height,
            "warm_start_bitrate_kbps":history.warm_start.bitrate_kbps,
            "warm_start_denoise":history.warm_start.denoise,
            "warm_start_sharpen":history.warm_start.sharpen,
            "basis":format!("{:?}",history.basis),
            "recorded":history.recorded,
        })),
    })
    .to_string())
}

pub fn cli(a: &[String]) -> R<String> {
    // Development declarations and their digests are diagnostics. Ordinary
    // calls use embedded controls and validate their actual operation inputs.
    if a.get(1).is_some_and(|arg| arg == "--widget-diagnostics") {
        return cli_widget_diagnostics();
    }
    let _ = disc_os_ffi::capture_devices::set_dpi_awareness();
    let mut a = crate::engine_cli::configure_and_strip_memory_budget_cli(a)?;
    a = crate::engine_cli::configure_and_strip_streaming_limits_cli(&a)?;
    a = crate::engine_cli::configure_and_strip_hardware_decode_cli(&a)?;
    a = capture_cli_overrides(&a)?;
    if a.iter().any(|v| v == "--accel-probe") {
        return crate::engine_cli::accelerator_probe(&a);
    }
    if a.iter().any(|v| v == "--accel-bench") {
        return crate::engine_cli::accelerator_bench(&a);
    }
    if a.iter().any(|v| v == "--accel-decode") {
        return crate::engine_cli::accelerator_decode(&a);
    }
    let guided_dvd = a.get(1).is_some_and(|s| s == "--guided-dvd");
    if guided_dvd {
        a[1] = "--queen-dvd".into();
    }
    let a = &a[..];
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    if let Some(name) = crate::engine_cli::operation_name(arg(1)?).filter(|&name| {
        name != "dvd_nav"
            || a.get(2)
                .is_some_and(|arg| arg.trim_start().starts_with('{'))
    }) {
        return cli_operation(name, &a[2..]);
    }
    match arg(1)?{
    "--scene-transition" | "--studio-transition" | "--studio-transition-frame" | "--studio-transition-override" => {
        let method = match arg(1)? {
            "--studio-transition-frame" => "studio_transition_frame",
            "--studio-transition-override" => "studio_transition_override",
            _ => "studio_transition",
        };
        let request = serde_json::from_str(arg(2)?).map_err(|e| format!("Transition JSON: {e}"))?;
        crate::bridge::State::default().transition_command(method, &request).map(|v| v.to_string())
    },
    "--studio" => cli_studio(a),
    "--help" | "-h" => Ok(crate::engine_cli::help()),
    "--guided" => crate::guided::cli(&a[2..]),
    "--vsr-status" => cli_vsr_status(),
    "--settings-get" | "--settings-set" | "--settings-describe" => crate::engine_cli::settings_command(&a[1..]),
    "--moved-media-status" | "--moved-media-scan" | "--moved-media-relink"
    | "--moved-media-retry" | "--moved-media-skip" | "--moved-media-remove" => cli_moved_media(a),
    "--retry-disc"=>cli_retry_disc(a),
    "--library-scan"=>cli_library_scan(a),
    "--playbook-list"=>crate::engine_cli::playbook_list(&a[2..]),
    "--playbook-run"=>crate::engine_cli::playbook_run(&a[2..]),
    "--hotkey-profile"=>crate::engine_cli::hotkey_profile(&a[2..]),
    "--macro-run"=>crate::engine_cli::macro_run(&a[2..]),
    "--organize"=>crate::engine_cli::organize(&a[2..]),
    "--catalog-scan"=>crate::engine_cli::catalog_scan(&a[2..]),
    "--disc-plan"=>crate::series::inspect(Path::new(arg(2)?),arg(3)?),
    "--disc-log"=>crate::reliability::export().map(|p|p.display().to_string()),
    "--resume-chapters"=>crate::queue::resume_chapters(arg(2)?),
    "--set-title" | "--check-sync" | "--resync-audio" | "--auto-resync-audio" => cli_resync_commands(a),
    "--resume-queen"=>crate::queue::resume_queen(arg(2)?,arg(3)?),
    "--dvd-selection"=>crate::playback::preferred(Path::new(arg(2)?),arg(3)?.parse().map_err(|_|"Invalid title")?,arg(4)?.parse().map_err(|_|"Invalid track")?).map(|v|v.to_string()),
    "--check-dvd-read"=>crate::playback::check_reader(Path::new(arg(2)?)).map(|_|"DVD reader confirmed end of title".into()),
    "--dvd-play"=>crate::playback::capture(Path::new(arg(2)?),Path::new(arg(3)?),Path::new(a.get(4).map(String::as_str).unwrap_or(""))),
    "--dvd-nav" if arg(2)? == "--subpicture" => crate::dvd_nav::operation(&serde_json::json!({
        "action":"subpicture_png", "packet":arg(3)?, "palette":arg(4)?, "output":arg(5)?
    })).map(|result| result["path"].as_str().unwrap_or_default().to_owned()),
    "--dvd-nav" if arg(2)? == "--menu" => {
        let mut input = serde_json::json!({"action":"menu_picture","source":arg(3)?,"output":arg(4)?});
        if let Some(state) = a.get(5) { input["state"] = state.as_str().into(); }
        for (index, key) in ["button", "millis", "menu_title", "menu_number"].iter().enumerate() {
            if let Some(value) = a.get(index + 6) {
                input[*key] = value.parse::<u64>().map_err(|_|format!("Invalid {key}"))?.into();
            }
        }
        crate::engine_cli::operation("dvd_nav", &input.to_string()).map(|value| value.to_string())
    },
    "--dvd-nav"=>crate::dvd_nav::Navigator::open(Path::new(arg(2)?)).map(|nav|nav.summary().to_string()),
    "--queen-plan"=>crate::planner::plan(Path::new(arg(2)?)),
    "--queen-recover-timing"=>crate::planner::recover_timing(Path::new(arg(2)?)),
    "--queen-recheck-audio"=>crate::planner::recheck_audio(Path::new(arg(2)?)),
    "--queen-render"=>crate::planner::render(Path::new(arg(2)?)),
    "--queen-verify"=>crate::planner::verify(Path::new(arg(2)?),arg(3)?),
    "--queen-collect"=>crate::queue::collect_queen(Path::new(arg(2)?),Path::new(arg(3)?),arg(4)?),
    "--queen-dvd"=>cli_queen_dvd(a, guided_dvd),
    "--drives"=>Ok(drives().iter().map(|d|{let title=if d.key.is_empty(){lookup(&d.label)}else{crate::queue::drive_title(&d.root,&d.label,d)};format!("{} {} {}",d.root.display(),d.kind,title)}).collect::<Vec<_>>().join("\n")),
    "--watch-drives"=>watch_drives(a),
    "--probe"=>{
        let path=Path::new(arg(2)?);
        match media::probe(path){
            Ok(info)=>Ok(format!("{info:?}")),
            Err(e)=>crate::queue::source_metadata(path).map(|v|v.to_string()).map_err(|_|e)
        }
    },
    "--scan"=>Ok(scan(Path::new(arg(2)?))?.iter().map(|j|j.summary()).collect::<Vec<_>>().join("\n")),
    "--convert"=>cli_convert(a),
    "--import"=>cli_import(a),
    "--capture-basic"=>cli_capture_basic(a),
    "--capture-test"=>cli_capture_test(a),
    "--capture-e2e-proof"=>{
        let input=std::path::absolute(arg(2)?).msg()?;
        let out=std::path::absolute(arg(3)?).msg()?;
        let mut options=crate::screen_capture::e2e::ProofOptions::default();
        if let Some(i)=a.iter().position(|s|s=="--capture-e2e-max-frames"){
            options.max_frames=arg(i+1)?.parse().map_err(|_|"Invalid picture count")?;
        }
        if let Some(i)=a.iter().position(|s|s=="--capture-e2e-upscale"){
            options.upscale_target=Some(arg(i+1)?.parse().map_err(|_|"Invalid upscale target")?);
        }
        let receipt=crate::screen_capture::e2e::run_proof(&input,&out,&options)?;
        Ok(receipt.to_text())
    },
    "--list-displays"=>crate::capture_select::cli_list_displays(a),
    "--list-windows"=>crate::capture_select::cli_list_windows(a),
    "--capture-display"=>crate::capture_select::cli_capture(a),
    "--detect-region"=>crate::capture_select::cli_detect_region(a),
    "--capture-settings"=>crate::capture_select::cli_show_settings(a),
    "--capture-source"=>crate::capture_select::cli_set_setting_args(crate::capture_select::SOURCE_KEY, a),
    "--capture-region"=>crate::capture_select::cli_set_setting_args(crate::capture_select::REGION_KEY, a),
    "--capture-region-mode"=>crate::capture_select::cli_set_setting_args(crate::capture_select::REGION_MODE_KEY, a),
    "--capture-dpi-framing"=>crate::capture_select::cli_set_setting_args(crate::capture_select::DPI_FRAMING_KEY, a),
    "--capture-window-method"=>crate::capture_select::cli_set_setting_args(crate::capture_select::WINDOW_METHOD_KEY, a),
    "--capture-cursor"=>crate::capture_select::cli_set_setting_args(crate::capture_select::CAPTURE_CURSOR_KEY, a),
    "--export"=>{let p=Path::new(arg(2)?);let mut f=fs::File::create_new(p).msg()?;std::io::Write::write_all(&mut f,Config::load().data().as_bytes()).msg()?;Ok("Exported".into())},
    "--upscale"=>cli_upscale(a),
    "--pipeline"=>cli_pipeline(a),
 "--verify-delivery"=>crate::engine_cli::verify_delivery(&a[2..]),
 "--deliver-network"=>crate::engine_cli::deliver_network(&a[2..]),
 "--verify-network-target"=>crate::engine_cli::verify_network_target(&a[2..]),
 "--memory-budget-status"=>crate::engine_cli::memory_budget_status(&a[2..]),
 "--disc-fingerprint"=>crate::engine_cli::disc_fingerprint(&a[2..]),
 "--preset-list"=>crate::engine_cli::preset_list(&a[2..]),
 "--presets"=>{
     let text = crate::restore_presets::cli(&a, &crate::ai_providers::config_path(&crate::queue::home()))
         .unwrap_or_else(|| "The restore presets reported nothing".into());
     if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
         if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
             return Err(err.to_owned());
         }
     }
     Ok(text)
 }
 "--hevc-av1-inspect"=>crate::engine_cli::hevc_av1_inspect(&a[2..]),
 "--radio-capture"=>crate::stream_ingest::cli_radio_capture(&a),
 "--radio-catalog"=>{crate::engine_cli::sync_memory_budget_settings()?; crate::stream_ingest::cli_radio_catalog(&a)},
 "--radio-wishlist"=>crate::stream_ingest::cli_radio_wishlist(&a),
 "--podcast"=>crate::stream_ingest::cli_podcast(&a),
 "--audio-master-check"=>crate::engine_cli::audio_master_check(&a[2..]),
 "--batch-queue-status"=>crate::engine_cli::batch_queue_status(&a[2..]),
 "--scene-qc-summary"=>crate::engine_cli::scene_qc_summary(&a[2..]),
 "--content-match"=>crate::engine_cli::content_match(&a[2..]),
 "--detail-reconstruct"=>crate::engine_cli::detail_reconstruct(&a[2..]),
 "--grain-analyse"=>crate::engine_cli::grain_analyse(&a[2..]),
 "--denoise-grain"=>crate::engine_cli::denoise_grain_file(&a[2..]),
 "--hdr-dynamic-meta"=>crate::engine_cli::hdr_dynamic_meta(&a[2..]),
 "--hdr-gainmap"=>crate::engine_cli::hdr_gainmap(&a[2..]),
 "--overlay-detect"=>crate::engine_cli::overlay_detect(&a[2..]),
 "--quality-guard"=>crate::engine_cli::quality_guard(&a[2..]),
 "--recipe-history"=>crate::engine_cli::recipe_history(&a[2..]),
 "--bdmv-scan"=>crate::engine_cli::bdmv_scan(&a[2..]),
 _=>Err("Use --drives, --probe FILE, --scan ROOT, --import SOURCE MOVIES [source|1080|2160] [--name TITLE] [--title N] [--cpu] [--detail] [--exchange DIR], or --export FILE. DVD: --guided-dvd SOURCE MOVIES (alias --queen-dvd). Navigation: --dvd-nav ROOT, --dvd-nav --subpicture PACKET PALETTE OUTPUT, or --dvd-nav '{\"action\":\"play\",\"source\":\"ROOT\",\"output\":\"MOVIE.mp4\",\"title\":1,\"chapter\":0,\"angle\":1,\"audio\":0,\"subtitle\":0}' [chapter, angle, audio, subtitle optional]. Render output: video MP4/MKV/MOV or audio WAV/FLAC/ALAC/M4A/MP3/MP2/AAC/AC-3/AIFF/OGG/Opus. Watch: --render-queue watch_start JSON; enter stop to end the watch console. Studio: --settings-describe, --settings-get KEY, --settings-set KEY=VALUE, --playbook-list, --playbook-run NAME [--var K=V], --hotkey-profile FILE [--save OUT] [--macro-run NAME], --macro-run NAME [--hotkey-profile FILE], --organize DIR [--extensions LIST] [--catalog FILE] [--apply], --catalog-scan DIR [--extensions LIST] [--catalog FILE]. Control surface: --midi-control ACTION [JSON] (devices, profiles, state, bind, unbind, learn_start, learn_cancel, profile_save, profile_delete, profile_export, profile_import, profile_activate, feedback, actions, run, listen). Use -- followed by the operation key with hyphens and a JSON object. Library scan: --library-scan ROOT [--guided] (alias --queen). Upscale: --upscale INPUT OUTPUT WxH OWxOH [--backend COMMAND] [--denoise|--no-denoise] [--sharpen|--no-sharpen] [--grain-mode off|remove|preserve|synthesize]. Pipeline: --pipeline SOURCE OUTPUT [PROFILE] [--soundtrack source|FILE] [--backend COMMAND] [--weights FILE] [--cpu] [--denoise] [--sharpen] [--loudness LUFS] [--standard|--performance|--yolo] [--high|--maximum]. Capture proof: --capture-e2e-proof SOURCE OUTDIR [--capture-e2e-max-frames N] [--capture-e2e-upscale HEIGHT]. Engine commands: --drive-health FILE, --verify-delivery SOURCE DESTINATION [FILE-NAME], --deliver-network SOURCE DESTINATION [FILE-NAME], --verify-network-target DIRECTORY, --memory-budget-status, --disc-fingerprint ROOT [VOLUME-LABEL], --preset-list [ID], --presets [ID [W H [TARGET]] | --auto W H [TARGET]] [--ask], --vhs-calibrate INPUT OUTPUT [options], --vhs-restore INPUT OUTPUT [options], --legacy-intake PATH [...], --hevc-av1-inspect FILE, --audio-master-check FILE, --batch-queue-status [CHECKPOINT], --scene-qc-summary SOURCE, --bdmv-scan ROOT. Content identity: --content-match SOURCE [SOURCE ...] [--library FILE] [--sound FILE]. Picture engines: --detail-reconstruct SOURCE [SOURCE ...], --grain-analyse SOURCE, --denoise-grain INPUT OUTPUT WxH off|remove|preserve|synthesize (raw RGBA), --hdr-dynamic-meta SOURCE, --hdr-gainmap SOURCE OUTPUT, --overlay-detect SOURCE, --quality-guard SOURCE DELIVERED, --recipe-history FILE | --recipe-history --warm-start SOURCE FILE. Accelerator: --accel-probe, --accel-bench INPUT --out DIR [--scale N]. Shared settings: --accelerator auto|npu|gpu|cpu|dsp, --accel-tile N, --accel-halo N, --accel-budget-ms MS, --memory-budget-mode standard|performance|yolo, --yolo. Monitor capture: --list-displays [--json] [--layout FILE], --list-windows [--json] [--layout FILE], --capture-display IDS|all|primary|window:ID [--region X,Y,W,H] [--ai-region] [--layout FILE] --out FILE, --detect-region SOURCE [--ai-region] [--layout FILE], --capture-settings, --capture-source SPEC, --capture-region X,Y,W,H, --capture-region-mode manual|ai, --capture-dpi-framing on|off. Capture runtime overrides (any command): --capture-bitrate K, --capture-fps N, --capture-rate-control cbr|vbr|cqp|lossless, --capture-codec h264|hevc|av1, --capture-keyframes N, --capture-bframes N, --capture-lookahead N, --capture-timing cfr|vfr, --capture-container hybrid_mp4|mp4|mkv|mov|ts|flv|fmp4, --capture-audio-tracks LIST, --capture-audio-hz N, --capture-audio-channels N, --capture-audio-bitrate K, --capture-ad-skip-enter-frames N, --capture-ad-skip-resume-frames N, --capture-ad-skip-chroma-min N, --capture-ad-skip-luma-min N, --capture-ad-skip-motion-min N, --capture-ad-skip-black-luma-max N, --capture-ad-skip-dark-luma-max N, --capture-ad-skip-bright-luma-min N, --capture-ad-skip-dark-scene-luma-max N, --capture-ad-skip-dark-pct-min N, --capture-ad-skip-grayscale-chroma-max N, --capture-ad-skip-low-sat-chroma-max N, --capture-ad-skip-static-motion-max N, --capture-ad-skip-audio-gate-dbfs-tenths N, --capture-ad-skip-audio-loud-dbfs-tenths N, --capture-ad-skip-credits-dark-pct-min N, --capture-ad-skip-credits-bright-pct-min N, --capture-ad-skip-credits-bright-pct-max N, --capture-ad-skip-credits-chroma-max N, --capture-ad-skip-credits-motion-min N".into())
 }
}

/// Exercise the authoring checks without making any unrelated command,
/// listener or window depend on copies of widget documents on disk.
#[test]
fn shipped_widget_declarations() {
    crate::capture_studio_widgets::validate_shipped_declarations().unwrap();
    crate::studio_shell::validate_shipped_studio_shell().unwrap();
    crate::hdr_replay_widgets::validate_shipped_declarations().unwrap();
    crate::codec_widgets::validate_shipped_codec_declarations().unwrap();
    crate::monitor_picker::validate_shipped_declaration().unwrap();
    crate::restore_widgets::validate_shipped_restore_declarations().unwrap();
    crate::scaling_widgets::validate_shipped_scaling_declarations().unwrap();
}

#[cfg(test)]
mod capture_test_validation_tests {
    use super::capture_test_duration;

    #[test]
    fn capture_test_duration_defaults_and_honors_positive_seconds() {
        assert_eq!(capture_test_duration(None).unwrap(), 2);
        assert_eq!(capture_test_duration(Some("31")).unwrap(), 31);
        assert_eq!(
            capture_test_duration(Some("18446744073709551615")).unwrap(),
            u64::MAX
        );
    }

    #[test]
    fn capture_test_duration_rejects_invalid_values() {
        for value in ["0", "-1", "not-a-number", "18446744073709551616"] {
            assert!(
                capture_test_duration(Some(value)).is_err(),
                "accepted {value}"
            );
        }
    }
}

// The headless disc watch: scan the optical drives, confirm insertions
// and removals, schedule confirmed discs onto the ingest queue, run the
// queue and apply the tray policy after each job. Auto-eject Off holds
// the tray whatever else is true.
fn watch_drives(a: &[String]) -> R<String> {
    use crate::drive_watcher::{
        classify_destination, scan_drives, DriveWatcher, IngestPolicy, TrayDecision, TrayPolicy,
        WatchPolicy, CHECKPOINT_FILE, DEFAULT_MAX_ATTEMPTS,
    };
    use crate::network_delivery::DestinationKind;
    use std::{
        thread,
        time::{Duration, Instant},
    };
    let cfg = Config::load();
    cfg.validate()?;
    let bounded = a.get(2).and_then(|s| s.parse::<u64>().ok());
    let deadline = bounded.map(|secs| Instant::now() + Duration::from_secs(secs));
    let checkpoint = home().join(CHECKPOINT_FILE);
    let watch = WatchPolicy::default();
    let tray = TrayPolicy {
        auto_eject: cfg.eject,
    };
    let ingest = IngestPolicy::new(cfg.dest.clone(), cfg.auto, DEFAULT_MAX_ATTEMPTS)?;
    let mut watcher = match DriveWatcher::restore(&checkpoint, watch, tray, ingest.clone()) {
        Ok(watcher) => watcher,
        Err(e) => {
            eprintln!("{e}");
            eprintln!("Starting a fresh watch state.");
            DriveWatcher::new(watch, tray, ingest)
        }
    };
    let kind = classify_destination(Path::new(&cfg.dest));
    eprintln!(
        "Watching drives. Auto-ingest {} · destination {} ({})",
        if cfg.auto { "on" } else { "off" },
        cfg.dest,
        if kind == DestinationKind::Network {
            "network storage"
        } else {
            "local folder"
        }
    );
    loop {
        for event in watcher.observe(&scan_drives()) {
            eprintln!("{}", event.summary());
        }
        if let Err(e) = watcher.checkpoint(&checkpoint) {
            eprintln!("{e}");
        }
        while let Some(id) = watcher.queue().next_id() {
            let job = watcher
                .queue()
                .get(id)
                .expect("the queue listed it")
                .clone();
            let drive = Drive {
                root: job.root.clone(),
                label: job.label.clone(),
                key: job.drive.clone(),
                kind: job.kind.clone(),
            };
            watcher.queue_mut().start(id)?;
            eprintln!("Ingesting {} from {}", job.label, job.drive);
            let (tx, rx) = mpsc::channel();
            let mut j = Job::new(job.root.clone(), Some(drive.clone()));
            j.trigger = "auto";
            j.spawn(tx, cfg.clone(), false);
            let mut last = None;
            for x in rx {
                eprintln!("{} {:.0}% {}", x.phase, x.pct * 100., x.note);
                last = Some(x);
            }
            let outcome = last
                .as_ref()
                .map(|x| x.phase.clone())
                .unwrap_or_else(|| "Interrupted".into());
            let max_attempts = watcher.ingest_policy().max_attempts;
            if outcome == "Saved" {
                watcher.queue_mut().deliver(id)?;
            } else {
                watcher.queue_mut().fail(id, max_attempts, &outcome)?;
            }
            // Re-observe so the tray decision reads the drive as it is
            // now, then apply the tray policy.
            for event in watcher.observe(&scan_drives()) {
                eprintln!("{}", event.summary());
            }
            if watcher.tray_decision(&job.drive, false) == TrayDecision::Eject {
                match crate::disc::eject(&drive) {
                    Ok(()) => eprintln!("Tray ejected"),
                    Err(e) => eprintln!("Tray held: {e}"),
                }
            }
            if let Err(e) = watcher.checkpoint(&checkpoint) {
                eprintln!("{e}");
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok("Watch stopped".into());
            }
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Ok("Watch stopped".into());
        }
        thread::sleep(Duration::from_secs(2));
    }
}

#[cfg(test)]
mod hw_decode_cli_tests {
    use super::*;
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::RealH264Encoder,
        hardware_decode::{
            hardware_decode_config, set_hardware_decode_config, HardwareDecodeConfig,
        },
        hw_decode::{self, DecoderChoice},
        mp4::Mp4Writer,
        types::{MediaTags, MemoryPolicy},
    };
    use disc_os_ffi::video_decode::{BitDepth, VideoCodec};
    use serde_json::Value;

    #[test]
    fn no_hw_decode_cli_flag_disables_d3d11va_on_auto_policy_and_decodes_real_media() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("no-hw-decode-cli");
        crate::overrides::clear_cli_overrides();
        let prev_cfg = hardware_decode_config();
        set_hardware_decode_config(HardwareDecodeConfig::default());
        hw_decode::set_session_accelerator(Some("auto"));

        let dir = crate::queue::home().join("cli-no-hw-decode");
        fs::create_dir_all(&dir).unwrap();
        let mp4_path = dir.join("real_clip.mp4");
        let out_dir = dir.join("decoded");

        let (w, h) = (64usize, 48usize);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 24, 600);
        let mut writer = Mp4Writer::create(
            &mp4_path,
            w as u32,
            h as u32,
            24,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        for f in 0..3usize {
            let mut y = vec![0u8; w * h];
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = (24 + ((row * 3 + col * 5 + f * 17) % 190)) as u8;
                }
            }
            let u = vec![104u8; (w / 2) * (h / 2)];
            let v = vec![152u8; (w / 2) * (h / 2)];
            let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, f as u64 * 41_667, f == 0);
            writer
                .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
                .unwrap();
        }
        writer.finish().unwrap();

        let args: Vec<String> = [
            "disc-library",
            "--no-hw-decode",
            "--accel-decode",
            mp4_path.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--max-frames",
            "2",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let raw = cli(&args).expect("--no-hw-decode --accel-decode must succeed");
        let parsed: Value = serde_json::from_str(&raw).expect("valid JSON decode report");

        assert_eq!(hw_decode::active_accelerator_policy(), "auto");
        assert_eq!(
            hw_decode::plan(VideoCodec::H264, BitDepth::Eight).choice,
            DecoderChoice::Software
        );
        assert_eq!(
            hw_decode::plan(VideoCodec::Hevc, BitDepth::Eight).choice,
            DecoderChoice::Software
        );
        assert_eq!(
            hw_decode::plan(VideoCodec::Av1, BitDepth::Eight).choice,
            DecoderChoice::Software
        );
        assert_eq!(parsed["requested_policy"], "auto", "{parsed}");
        assert_eq!(parsed["planned_decoder"], "software", "{parsed}");
        assert_eq!(parsed["actual_decoder"], "software", "{parsed}");
        assert_eq!(parsed["bytes_read_back"], 0, "{parsed}");
        assert_eq!(parsed["host_transfers"], 0, "{parsed}");
        assert_eq!(parsed["frames_decoded"], 2, "{parsed}");
        let written = parsed["written_frames"].as_array().expect("written_frames");
        assert_eq!(written.len(), 2);
        for frame_path in written {
            let p = Path::new(frame_path.as_str().expect("ppm path"));
            let bytes = fs::read(p).expect("read ppm");
            assert!(bytes.starts_with(b"P6\n"), "expected P6 PPM header");
        }

        // Passing `--hw-decode` restores runtime hardware decode enablement cleanly.
        let reenable_args: Vec<String> = ["disc-library", "--hw-decode"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        crate::engine_cli::configure_and_strip_hardware_decode_cli(&reenable_args)
            .expect("--hw-decode must succeed");
        assert!(hardware_decode_config().enabled);
        assert!(hw_decode::disabled_reason().is_none());

        crate::overrides::clear_cli_overrides();
        set_hardware_decode_config(prev_cfg);
        hw_decode::set_session_accelerator(None);
    }
}

#[cfg(test)]
mod ad_skip_cli_tests {
    use super::*;

    #[test]
    fn capture_cli_overrides_accept_uncapped_ad_skip_debounce_and_reject_invalid() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let args: Vec<String> = [
            "disc-library",
            "--capture-ad-skip-enter-frames",
            "250000",
            "--capture-ad-skip-resume-frames=90000",
            "--help",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let filtered = capture_cli_overrides(&args).expect("valid debounce flags");
        assert_eq!(filtered, vec!["disc-library", "--help"]);
        assert_eq!(
            crate::overrides::get_cli_override("capture_ad_skip_enter_frames"),
            Some(("--capture-ad-skip-enter-frames".into(), "250000".into()))
        );
        assert_eq!(
            crate::overrides::get_cli_override("capture_ad_skip_resume_frames"),
            Some(("--capture-ad-skip-resume-frames".into(), "90000".into()))
        );

        for bad in [
            vec!["disc-library", "--capture-ad-skip-enter-frames", "0"],
            vec!["disc-library", "--capture-ad-skip-resume-frames=0"],
            vec!["disc-library", "--capture-ad-skip-enter-frames=-5"],
            vec!["disc-library", "--capture-ad-skip-resume-frames", "abc"],
            vec!["disc-library", "--capture-ad-skip-enter-frames"],
        ] {
            let vec_s: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(
                capture_cli_overrides(&vec_s).is_err(),
                "invalid CLI debounce args must be refused: {vec_s:?}"
            );
        }
        crate::overrides::clear_cli_overrides();
    }

    #[test]
    fn normal_cli_help_lists_ad_skip_debounce_flags() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let help_text = crate::engine_cli::help();
        assert!(
            help_text.contains("--capture-ad-skip-enter-frames"),
            "normal --help must list --capture-ad-skip-enter-frames"
        );
        assert!(
            help_text.contains("--capture-ad-skip-resume-frames"),
            "normal --help must list --capture-ad-skip-resume-frames"
        );

        let args: Vec<String> = ["disc-library", "--help"]
            .into_iter()
            .map(String::from)
            .collect();
        let cli_out = cli(&args).expect("--help succeeds");
        assert!(cli_out.contains("--capture-ad-skip-enter-frames"));
        assert!(cli_out.contains("--capture-ad-skip-resume-frames"));
        assert!(cli_out.contains("--capture-ad-skip-chroma-min"));
        assert!(cli_out.contains("--capture-ad-skip-audio-loud-dbfs-tenths"));
        crate::overrides::clear_cli_overrides();
    }

    #[test]
    fn capture_cli_overrides_accept_all_live_ad_skip_thresholds_and_reject_out_of_range() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let args: Vec<String> = [
            "disc-library",
            "--capture-ad-skip-chroma-min",
            "110",
            "--capture-ad-skip-luma-min=80",
            "--capture-ad-skip-motion-min",
            "6",
            "--capture-ad-skip-black-luma-max=16",
            "--capture-ad-skip-dark-luma-max",
            "30",
            "--capture-ad-skip-bright-luma-min=190",
            "--capture-ad-skip-dark-scene-luma-max",
            "68",
            "--capture-ad-skip-dark-pct-min=55",
            "--capture-ad-skip-grayscale-chroma-max",
            "10",
            "--capture-ad-skip-low-sat-chroma-max=42",
            "--capture-ad-skip-static-motion-max",
            "3",
            "--capture-ad-skip-audio-gate-dbfs-tenths=-420",
            "--capture-ad-skip-audio-loud-dbfs-tenths",
            "-120",
            "--capture-ad-skip-credits-dark-pct-min=60",
            "--capture-ad-skip-credits-bright-pct-min",
            "3",
            "--capture-ad-skip-credits-bright-pct-max=30",
            "--capture-ad-skip-credits-chroma-max",
            "20",
            "--capture-ad-skip-credits-motion-min=4",
            "--help",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let filtered = capture_cli_overrides(&args).expect("all live threshold CLI flags valid");
        assert_eq!(filtered, vec!["disc-library", "--help"]);

        let mut resolved = crate::screen_capture::analysis::FrameAnalysisConfig::default();
        resolved.apply_cli_env_overrides();
        assert_eq!(resolved.ad_chroma_min, 110);
        assert_eq!(resolved.ad_luma_min, 80);
        assert_eq!(resolved.ad_motion_min, 6);
        assert_eq!(resolved.black_luma_max, 16);
        assert_eq!(resolved.dark_luma_max, 30);
        assert_eq!(resolved.bright_luma_min, 190);
        assert_eq!(resolved.dark_scene_luma_max, 68);
        assert_eq!(resolved.dark_pct_min, 55);
        assert_eq!(resolved.grayscale_chroma_max, 10);
        assert_eq!(resolved.low_sat_chroma_max, 42);
        assert_eq!(resolved.static_motion_max, 3);
        assert_eq!(resolved.audio_gate_dbfs_tenths, -420);
        assert_eq!(resolved.audio_loud_dbfs_tenths, -120);
        assert_eq!(resolved.credits_dark_pct_min, 60);
        assert_eq!(resolved.credits_bright_pct_min, 3);
        assert_eq!(resolved.credits_bright_pct_max, 30);
        assert_eq!(resolved.credits_chroma_max, 20);
        assert_eq!(resolved.credits_motion_min, 4);

        for bad in [
            vec!["disc-library", "--capture-ad-skip-chroma-min", "256"],
            vec!["disc-library", "--capture-ad-skip-luma-min=-1"],
            vec!["disc-library", "--capture-ad-skip-dark-pct-min=101"],
            vec![
                "disc-library",
                "--capture-ad-skip-audio-gate-dbfs-tenths=10",
            ],
            vec![
                "disc-library",
                "--capture-ad-skip-audio-loud-dbfs-tenths=-2500",
            ],
            vec![
                "disc-library",
                "--capture-ad-skip-motion-min",
                "not-a-number",
            ],
        ] {
            let vec_s: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(
                capture_cli_overrides(&vec_s).is_err(),
                "out-of-range CLI threshold must be refused: {vec_s:?}"
            );
        }
        crate::overrides::clear_cli_overrides();
    }
}
