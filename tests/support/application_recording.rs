// SPDX-License-Identifier: LicenseRef-MITNC-1.0

/// No display, default microphone or speaker output is used. Two unlinked
/// playback streams feed the process taps, and a third player is a private
/// virtual source selected by its exact name via the live microphone route.
#[cfg(target_os = "linux")]
#[test]
fn studio_records_labeled_applications_and_microphone() {
    use disc_library::media_pipeline::{mkv, mp4};
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) || !runtime_dir().join("pulse/native").exists() {
        eprintln!("Skipped live Studio capture: no local audio session with microphone support");
        return;
    }

    let mic_name = format!("recording-test-mic-{}", std::process::id());
    let signal = |name: &str, hz: f32, mic: bool| {
        let path = scratch.root.join(format!("{name}.wav"));
        write_tone(&path, hz, 30.0);
        let mut cmd = Command::new(pw_cat_path().unwrap());
        cmd.args(["-p", "--latency=256", "--target=0"]);
        if mic {
            cmd.arg("-P").arg(format!(
                "{{ media.class = Audio/Source node.virtual = true priority.session = 0 node.name = {mic_name} }}"
            ));
        }
        let child = cmd
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        ChildGuard {
            pid: child.id(),
            child,
        }
    };
    let _mic = signal("mic", 330.0, true);
    let game = signal("game", 710.0, false);
    let music = signal("music", 1570.0, false);
    wait_for_session(&scratch, game.pid);
    wait_for_session(&scratch, music.pid);
    let server = LiveServer::start(&scratch.root);
    let call = |name: &str, arguments: Value| {
        let response = server.request("tools/call", json!({"name":name, "arguments":arguments}));
        assert_ne!(response["result"]["isError"], true, "{name}: {response}");
        let data = &response["result"]["structuredContent"];
        assert!(data.is_object(), "{name}: {response}");
        data.clone()
    };
    let set = |key: &str, value: &str| {
        call("settings_set", json!({"key":key, "value":value}));
    };
    let sources = json!([
        {"label":"Game", "pid":game.pid, "gain_db":-12.0},
        {"label":"Music", "pid":music.pid, "program":false, "vod":false, "stream":false},
    ]);
    set("capture.app_audio_inputs", &sources.to_string());
    set("audio.mic_device_1", &mic_name);
    set("output.replay_buffer_enabled", "true");
    set("audio.bit_depth", "16");
    set("stream.vod_track_enabled", "true");
    set("stream.vod_track_index", "2");
    call(
        "encode_profile",
        json!({"codec":"h264","preference":"software"}),
    );
    call(
        "scene_new",
        json!({"name":"Signals", "width":64, "height":48}),
    );
    let expected = ["Program Mix", "Microphone", "Game", "Music", "VOD Clean"];
    for container in ["mkv", "mp4"] {
        set("output.container", container);
        set(
            "output.audio_encoder",
            if container == "mkv" { "pcm" } else { "aac" },
        );
        call(
            "capture_start",
            json!({"name":format!("signals-{container}")}),
        );
        std::thread::sleep(Duration::from_millis(1400));
        let status = call("studio_status", json!({}));
        assert_eq!(status["source_tracks"][1]["source"], "Game", "{status}");
        assert_eq!(status["source_tracks"][2]["source"], "Music");
        let result = call("capture_stop", json!({}));
        assert_eq!(result["recording_tracks"], json!(expected), "{result}");
        assert!(result["frames"].as_u64().unwrap() > 1);
        let path = Path::new(result["output"].as_str().unwrap());
        assert_eq!(path.extension().unwrap(), container);
        if container == "mp4" {
            let replay = call(
                "replay_save",
                json!({"name":"studio-replay","duration_seconds":5}),
            );
            assert_eq!(replay["audio_tracks"], json!(expected), "{replay}");
            let replay_tracks =
                mp4::read_tracks(Path::new(replay["saved"].as_str().unwrap())).unwrap();
            assert_eq!(
                replay_tracks
                    .iter()
                    .filter(|t| t.handler == *b"soun" && !t.sizes.is_empty())
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>(),
                expected
            );
            let tracks = mp4::read_tracks(path).unwrap();
            assert!(tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()));
            let audio = tracks
                .iter()
                .filter(|t| t.handler == *b"soun")
                .collect::<Vec<_>>();
            assert_eq!(
                audio.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
                expected
            );
            assert!(audio.iter().all(|t| t.codec == "mp4a"
                && !t.sizes.is_empty()
                && t.duration_ticks == audio[0].duration_ticks));
            // The AAC encoder pads constant-bitrate access units to equal
            // lengths. Compare their encoded payloads, not the size table.
            let mut file = fs::File::open(path).unwrap();
            assert!((0..audio[2].sizes.len()).any(|i| {
                mp4::read_sample(&mut file, audio[2], i).unwrap()
                    != mp4::read_sample(&mut file, audio[3], i).unwrap()
            }));
        } else {
            let doc = mkv::read_mkv_media(path).unwrap();
            assert!(doc
                .blocks
                .iter()
                .any(|b| b.track_number == 1 && !b.data.is_empty()));
            let audio = doc
                .tracks
                .iter()
                .filter(|t| t.track_type == 2)
                .collect::<Vec<_>>();
            assert_eq!(
                audio.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
                expected
            );
            let mut lengths = Vec::new();
            for (index, track) in audio.iter().enumerate() {
                assert_eq!(track.codec_id, "A_PCM/INT/LIT");
                let mono = doc
                    .blocks
                    .iter()
                    .filter(|b| b.track_number == track.track_number)
                    .flat_map(|b| b.data.chunks_exact(4))
                    .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0)
                    .collect::<Vec<_>>();
                lengths.push(mono.len());
                let peaks = [330.0, 710.0, 1570.0].map(|hz| {
                    mono.chunks_exact(4800)
                        .map(|x| tone_magnitude(x, 48000, hz))
                        .fold(0.0f32, f32::max)
                });
                let wanted = [
                    [true, true, false],
                    [true, false, false],
                    [false, true, false],
                    [false, false, true],
                    [false, true, false],
                ][index];
                for (have, want) in peaks.iter().zip(wanted) {
                    assert!(
                        if want { *have > 0.03 } else { *have < 0.02 },
                        "unexpected frequency content on {}: {peaks:?}",
                        track.name
                    );
                }
            }
            assert!(
                lengths[0] > 24000 && lengths.iter().all(|n| *n == lengths[0]),
                "{lengths:?}"
            );
        }
    }
}

/// Regression test for explicitly selected `capture.audio_input_device` (not
/// the legacy `audio.mic_device_1` fallback): verifies saved input settings
/// (rate, channels, sample format, and gain) apply end-to-end, that disabling
/// the Studio microphone suppresses live capture from the selected device, and
/// that an unavailable selected device does not fail setup while disabled.
#[cfg(target_os = "linux")]
#[test]
fn studio_selected_audio_input_device_records_and_honors_disable() {
    use disc_library::media_pipeline::mkv;
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) || !runtime_dir().join("pulse/native").exists() {
        eprintln!("Skipped live Studio selected-input test: no local audio session");
        return;
    }

    let mic_name = format!("selected-input-mic-{}", std::process::id());
    let signal = |name: &str, hz: f32, mic: bool| {
        let path = scratch.root.join(format!("{name}.wav"));
        write_tone(&path, hz, 30.0);
        let mut cmd = Command::new(pw_cat_path().unwrap());
        cmd.args(["-p", "--latency=256", "--target=0"]);
        if mic {
            cmd.arg("-P").arg(format!(
                "{{ media.class = Audio/Source node.virtual = true priority.session = 0 node.name = {mic_name} }}"
            ));
        }
        let child = cmd
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        ChildGuard {
            pid: child.id(),
            child,
        }
    };
    let _mic = signal("selected-mic", 330.0, true);
    let game = signal("selected-game", 710.0, false);
    wait_for_session(&scratch, game.pid);

    let server = LiveServer::start(&scratch.root);
    let call = |name: &str, arguments: Value| {
        let response = server.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_ne!(response["result"]["isError"], true, "{name}: {response}");
        let data = &response["result"]["structuredContent"];
        assert!(data.is_object(), "{name}: {response}");
        data.clone()
    };
    let set = |key: &str, value: &str| {
        call("settings_set", json!({"key": key, "value": value}));
    };
    let measure_mkv_track_tone = |path: &Path, track_name: &str, hz: f32| -> f32 {
        let doc = mkv::read_mkv_media(path).unwrap();
        let track = doc
            .tracks
            .iter()
            .find(|t| t.track_type == 2 && t.name == track_name)
            .unwrap_or_else(|| panic!("missing MKV audio track {track_name}"));
        let mono = doc
            .blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
            .flat_map(|b| b.data.chunks_exact(6))
            .map(|p| {
                let raw = i32::from_le_bytes([p[0], p[1], p[2], if p[2] & 0x80 != 0 { 0xFF } else { 0x00 }]);
                (raw as f32) / 8_388_608.0
            })
            .collect::<Vec<_>>();
        mono.chunks_exact(4800)
            .map(|x| tone_magnitude(x, 48000, hz))
            .fold(0.0f32, f32::max)
    };
    let count_nonzero_24bit_lsb = |path: &Path, track_name: &str| -> usize {
        let doc = mkv::read_mkv_media(path).unwrap();
        let track = doc
            .tracks
            .iter()
            .find(|t| t.track_type == 2 && t.name == track_name)
            .unwrap_or_else(|| panic!("missing MKV audio track {track_name}"));
        doc.blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
            .flat_map(|b| b.data.chunks_exact(3))
            .filter(|p| p[0] != 0)
            .count()
    };

    let sources = json!([{"label": "Game", "pid": game.pid}]);
    set("capture.app_audio_inputs", &sources.to_string());
    set("output.container", "mkv");
    set("output.audio_encoder", "pcm");
    set("audio.bit_depth", "24");
    call(
        "encode_profile",
        json!({"codec": "h264", "preference": "software"}),
    );
    call(
        "scene_new",
        json!({"name": "SelectedInput", "width": 64, "height": 48}),
    );

    // 1. Explicitly selected `capture.audio_input_device` (leaving `audio.mic_device_1`
    //    untouched at its default) with non-default saved rate, mono channel count,
    //    S24LE format, and 0 vs -12 dB gain.
    set("capture.audio_input_device", &mic_name);
    set("capture.audio_input_sample_rate_hz", "44100");
    set("capture.audio_input_channels", "1");
    set("capture.audio_input_sample_format", "s24le");
    set("capture.audio_input_gain_db", "0");

    call("capture_start", json!({"name": "selected-0db"}));
    std::thread::sleep(Duration::from_millis(1200));
    let res_0db = call("capture_stop", json!({}));
    assert_eq!(
        res_0db["recording_tracks"],
        json!(["Program Mix", "Microphone", "Game"]),
        "{res_0db}"
    );
    let backend_0db = res_0db["backend"].as_str().unwrap_or_default();
    assert!(
        backend_0db.contains("1ch, 44100 Hz, s24le"),
        "selected input must open with saved format: {backend_0db}"
    );
    let out_0db = Path::new(res_0db["output"].as_str().unwrap());
    let peak_0db = measure_mkv_track_tone(out_0db, "Microphone", 330.0);
    assert!(
        peak_0db > 0.03,
        "selected capture.audio_input_device must record 330 Hz tone (got {peak_0db})"
    );
    assert!(
        count_nonzero_24bit_lsb(out_0db, "Microphone") > 0,
        "24-bit Studio Microphone track must preserve sub-16-bit LSB precision"
    );
    assert!(
        count_nonzero_24bit_lsb(out_0db, "Program Mix") > 0,
        "24-bit Studio Program Mix must preserve sub-16-bit LSB precision"
    );

    set("capture.audio_input_gain_db", "-12");
    call("capture_start", json!({"name": "selected-minus12db"}));
    std::thread::sleep(Duration::from_millis(1200));
    let res_12db = call("capture_stop", json!({}));
    let peak_12db = measure_mkv_track_tone(
        Path::new(res_12db["output"].as_str().unwrap()),
        "Microphone",
        330.0,
    );
    assert!(
        peak_12db < peak_0db * 0.45,
        "-12 dB gain must attenuate selected input (0dB={peak_0db}, -12dB={peak_12db})"
    );

    // 2. Disabling Studio microphone (`audio.mic_device_1 = Disabled`) must stop
    //    capture even when `capture.audio_input_device` still names the live mic.
    set("audio.mic_device_1", "Disabled");
    set("capture.audio_input_gain_db", "0");
    call("capture_start", json!({"name": "selected-disabled-live"}));
    std::thread::sleep(Duration::from_millis(1000));
    let res_disabled_live = call("capture_stop", json!({}));
    assert_eq!(
        res_disabled_live["recording_tracks"],
        json!(["Program Mix", "Game"]),
        "disabled Studio mic must not create Microphone track for explicit capture.audio_input_device: {res_disabled_live}"
    );
    let disabled_path = Path::new(res_disabled_live["output"].as_str().unwrap());
    let leaked_mic = measure_mkv_track_tone(disabled_path, "Program Mix", 330.0);
    let game_tone = measure_mkv_track_tone(disabled_path, "Program Mix", 710.0);
    assert!(
        leaked_mic < 0.02,
        "disabled Studio mic must not leak 330 Hz from capture.audio_input_device into Program Mix (got {leaked_mic})"
    );
    assert!(
        game_tone > 0.03,
        "Game audio must remain active when Studio mic is disabled (got {game_tone})"
    );

    // 3. Disabling Studio microphone with an unavailable `capture.audio_input_device`
    //    must NOT fail setup.
    set(
        "capture.audio_input_device",
        "definitely-missing-studio-input",
    );
    call("capture_start", json!({"name": "selected-disabled-missing"}));
    std::thread::sleep(Duration::from_millis(700));
    let res_disabled_missing = call("capture_stop", json!({}));
    assert_eq!(
        res_disabled_missing["recording_tracks"],
        json!(["Program Mix", "Game"]),
        "{res_disabled_missing}"
    );
    assert!(res_disabled_missing["frames"].as_u64().unwrap_or(0) > 1);

    // 4. Re-enabling Studio microphone with that unavailable `capture.audio_input_device`
    //    must fail setup cleanly rather than silently substituting the default device.
    set("audio.mic_device_1", "Default");
    let failed = server.request(
        "tools/call",
        json!({"name": "capture_start", "arguments": {"name": "selected-enabled-missing"}}),
    );
    assert_eq!(
        failed["result"]["isError"],
        json!(true),
        "unavailable explicit capture.audio_input_device must fail when mic is enabled: {failed}"
    );
}

/// Regression test for Linux Studio default-device capture (`capture.audio_input_device`
/// empty or `"default"`): verifies saved `capture.audio_input_*` rate, channel count,
/// sample format, and gain are applied instead of falling back to hardcoded 48 kHz /
/// S16LE / DSP channel count.
#[cfg(target_os = "linux")]
#[test]
fn studio_default_device_applies_saved_input_settings_on_linux() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    let probe = scratch
        .command()
        .arg("--audio_input_capture")
        .arg(json!({"action": "probe", "device": "default", "duration_ms": 200}).to_string())
        .output()
        .expect("default device probe runs");
    if !probe.status.success() {
        eprintln!("Skipped live Linux default-device Studio test: default input unavailable");
        return;
    }

    let server = LiveServer::start(&scratch.root);
    let call = |name: &str, arguments: Value| {
        let response = server.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_ne!(response["result"]["isError"], true, "{name}: {response}");
        let data = &response["result"]["structuredContent"];
        assert!(data.is_object(), "{name}: {response}");
        data.clone()
    };
    let set = |key: &str, value: &str| {
        call("settings_set", json!({"key": key, "value": value}));
    };

    // Set DSP channel layout to 5.1 (6ch) so it clearly differs from saved
    // `capture.audio_input_channels = 1`.
    set("audio.channels", "surround_5_1");
    set("audio.mic_device_1", "Default");
    set("capture.audio_input_sample_rate_hz", "44100");
    set("capture.audio_input_channels", "1");
    set("capture.audio_input_sample_format", "s24le");
    set("capture.audio_input_gain_db", "-12");
    set("output.container", "mkv");
    set("output.audio_encoder", "pcm");
    set("audio.bit_depth", "16");
    call(
        "encode_profile",
        json!({"codec": "h264", "preference": "software"}),
    );
    call(
        "scene_new",
        json!({"name": "DefaultInput", "width": 64, "height": 48}),
    );

    for (tag, dev_val) in [("empty", ""), ("default", "default")] {
        set("capture.audio_input_device", dev_val);
        call("capture_start", json!({"name": format!("default-{tag}")}));
        std::thread::sleep(Duration::from_millis(800));
        let result = call("capture_stop", json!({}));
        assert!(result["frames"].as_u64().unwrap_or(0) > 1, "{result}");
        let backend = result["backend"].as_str().unwrap_or_default();
        assert!(
            backend.contains("Input ("),
            "Linux default-device Studio capture must open via InputStream path (got: {backend})"
        );
        if backend.contains("PipeWire Input") || backend.contains("PulseAudio Input") {
            assert!(
                backend.contains("1ch, 44100 Hz, s24le"),
                "PipeWire/PulseAudio default-device capture must apply saved 1ch/44100Hz/s24le instead of legacy 6ch/48000Hz/s16le (got: {backend})"
            );
        }
    }
}
