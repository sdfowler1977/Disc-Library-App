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
