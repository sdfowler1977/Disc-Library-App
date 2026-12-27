//! End-to-end takes through the served studio, local CLI and recorded film.
use super::*;
use base64::Engine;

fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = tag.to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

// Four frames at four fps. Color is green, the other half is a
// grayscale matte, and the embedded alpha changes on each frame.
fn overlay(path: &Path) {
    let mut stream = vec![0u8; 56];
    stream[..8].copy_from_slice(b"vidsDIB ");
    stream[20..24].copy_from_slice(&1u32.to_le_bytes());
    stream[24..28].copy_from_slice(&4u32.to_le_bytes());
    stream[32..36].copy_from_slice(&4u32.to_le_bytes());
    let mut format = vec![0u8; 40];
    for (at, value) in [(0, 40u32), (4, 4), (8, 2), (20, 32)] {
        format[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    format[12..16].copy_from_slice(&[1, 0, 32, 0]);
    let mut header = vec![0u8; 56];
    for (at, value) in [(0, 250000u32), (16, 4), (24, 1), (32, 4), (36, 2)] {
        header[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut strl = b"strl".to_vec();
    strl.extend(chunk(b"strh", &stream));
    strl.extend(chunk(b"strf", &format));
    let mut hdrl = b"hdrl".to_vec();
    hdrl.extend(chunk(b"avih", &header));
    hdrl.extend(chunk(b"LIST", &strl));
    let mut movie = b"movi".to_vec();
    for alpha in [0, 128, 255, 0] {
        let row = [
            0, 255, 0, alpha, 0, 255, 0, alpha, 0, 0, 0, alpha, 255, 255, 255, alpha,
        ];
        movie.extend(chunk(b"00db", &row.repeat(2)));
    }
    let mut avi = b"AVI ".to_vec();
    avi.extend(chunk(b"LIST", &hdrl));
    avi.extend(chunk(b"LIST", &movie));
    fs::write(path, chunk(b"RIFF", &avi)).unwrap();
}

fn scenes(server: &Harness) {
    for (name, color) in [("First", "0000ff"), ("Second", "ff0000")] {
        server.ok("scene_new", json!({"name":name,"width":96,"height":64}));
        server.ok(
            "source_switch",
            json!({"scene":name,"kind":"color","id":color,"layer":"Fill"}),
        );
    }
    server.ok("scene_switch", json!({"scene":"First","transition":"cut"}));
}

fn cli(server: &Harness, flag: &str, args: &[String]) -> V {
    let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &server.data)
        .arg(flag)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{flag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn pixels(result: &V) -> Vec<u8> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(result["rgba_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(bytes.len(), 96 * 64 * 4);
    bytes
}

#[test]
fn transition_pixels_and_scoped_failure_through_cli_and_rpc() {
    let server = Harness::start("transition-frames");
    scenes(&server);
    let frame = |mut input: V, elapsed| {
        input["elapsed_ms"] = json!(elapsed);
        input["scene"] = json!("Second");
        input["from"] = json!("First");
        server.ok("studio_transition_frame", input)
    };
    let blue = [0, 0, 255, 255];
    let red = [255, 0, 0, 255];
    let default = frame(json!({}), 150);
    assert_eq!(default["duration_ms"], 300);
    assert_eq!(default["transition"], "fade");
    assert_eq!(&pixels(&default)[..4], &[128, 0, 128, 255]);
    assert_eq!(&pixels(&frame(json!({"transition":"cut"}), 0))[..4], &red);
    assert_eq!(
        &pixels(&frame(
            json!({"transition":"fade_to_color","color":"00ff00"}),
            150
        ))[..4],
        &[0, 255, 0, 255]
    );
    for kind in ["swipe", "slide"] {
        let p = pixels(&frame(
            json!({"transition":kind,"direction":"left","softness_px":0}),
            150,
        ));
        assert_eq!(&p[..4], &blue);
        assert_eq!(&p[95 * 4..96 * 4], &red);
    }
    let image = server.data.join("gradient.ppm");
    fs::write(&image, b"P6\n2 1\n255\n\x00\x00\x00\xff\xff\xff").unwrap();
    for invert in [true, false] {
        let p = pixels(&frame(
            json!({"transition":"luma_wipe","luma_path":image,"invert":invert,"softness_px":0}),
            150,
        ));
        assert_eq!(&p[..4], if invert { &blue } else { &red });
        assert_eq!(&p[95 * 4..96 * 4], if invert { &red } else { &blue });
    }
    let ramp = pixels(&frame(
        json!({"transition":"luma_wipe","direction":"down","invert":true,"softness_px":10}),
        150,
    ));
    assert_eq!(&ramp[..4], &blue);
    assert_eq!(&ramp[ramp.len() - 4..], &red);
    assert!(ramp.chunks_exact(4).any(|p| p[0] > 0 && p[2] > 0));
    let video = server.data.join("overlay.avi");
    overlay(&video);
    let options = json!({"scene":"Second","transition":"stinger","stinger_path":video,"point_ms":375,"audio":"none"});
    server.ok("studio_transition_override", options.clone());
    let before = frame(json!({}), 374);
    assert_eq!(before["duration_ms"], 1000);
    assert_eq!(before["audio_gains"], json!([65535, 0]));
    assert_eq!(&pixels(&before)[..4], &[0, 128, 127, 255]);
    let after = frame(json!({}), 375);
    assert_eq!(&pixels(&after)[..4], &[127, 128, 0, 255]);
    assert_eq!(after["audio_gains"], json!([0, 65535]));
    assert_eq!(&pixels(&frame(json!({}), 500))[..4], &[0, 255, 0, 255]);
    assert_eq!(&pixels(&frame(json!({}), 1000))[..4], &red);
    assert_eq!(
        frame(json!({"audio":"fade_out_in"}), 375)["audio_gains"],
        json!([0, 0])
    );
    assert_eq!(
        frame(json!({"audio":"crossfade"}), 500)["audio_gains"],
        json!([32768, 32768])
    );
    let faded = frame(
        json!({"media_fade_out_ms":1000, "audio":"crossfade", "audio_shape":"equal_power"}),
        500,
    );
    assert_eq!(&pixels(&faded)[..4], &[128, 128, 0, 255]);
    assert_eq!(faded["audio_gains"], json!([46340, 46340]));
    let stacked = pixels(&frame(json!({"matte":"top_bottom"}), 600));
    assert_eq!(&stacked[..4], &[73, 182, 0, 255]);
    assert_eq!(&stacked[95 * 4..96 * 4], &[255, 255, 255, 255]);
    let paired = pixels(&frame(json!({"matte":"side_by_side"}), 600));
    assert_eq!(&paired[..4], &red);
    assert_eq!(&paired[95 * 4..96 * 4], &[0, 255, 0, 255]);
    let request = json!({"scene":"Second","from":"First","elapsed_ms":375});
    let local = cli(&server, "--studio-transition-frame", &[request.to_string()]);
    assert!(
        local == after,
        "the saved override must survive a fresh process"
    );
    let descriptions = cli(&server, "--settings-describe", &[]);
    for suffix in [
        "kind",
        "duration_ms",
        "softness_px",
        "color",
        "direction",
        "point_ms",
        "audio",
        "audio_shape",
        "audio_fade_in_ms",
        "audio_fade_out_ms",
        "media_fade_in_ms",
        "media_fade_out_ms",
        "stinger_path",
        "matte",
        "luma_path",
        "invert",
    ] {
        let key = format!("video.transition_{suffix}");
        let row = descriptions
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["key"] == key)
            .unwrap_or_else(|| panic!("missing {key}"));
        assert_eq!(
            row["scene_parameter"],
            if suffix == "kind" {
                "transition"
            } else {
                suffix
            }
        );
        if suffix == "kind" {
            assert_eq!(row["choices"].as_array().unwrap().len(), 7);
        }
    }
    assert!(server
        .fails(
            "studio_transition_override",
            json!({"scene":"Second","color":"12xxFF"})
        )
        .contains("RRGGBB"));
    let invalid = server.fails(
        "studio_transition",
        json!({"scene":"Second","transition":"mystery"}),
    );
    assert!(invalid.contains("transition"), "{invalid}");
    assert!(server
        .fails(
            "studio_transition",
            json!({"scene":"Second","point_ms":1001})
        )
        .contains("1001"));
    assert!(server
        .fails(
            "studio_transition",
            json!({"scene":"Second","stinger_path":"missing.avi"})
        )
        .contains("missing.avi"));
    assert_eq!(
        server.ok("studio_status", json!({}))["scene"]["name"],
        "First"
    );
    assert_eq!(
        server.ok(
            "studio_transition",
            json!({"scene":"Second","transition":"cut"})
        )["duration_ms"],
        0
    );
    assert_eq!(
        server.ok("scene_switch", json!({"scene":"First"}))["transition"],
        "fade"
    );
    assert_eq!(
        server.ok("scene_switch", json!({"scene":"Second"}))["transition"],
        "stinger"
    );
    server.ok(
        "studio_transition_override",
        json!({"scene":"Second","clear":true}),
    );
    server.ok(
        "settings_set",
        json!({"key":"video.transition_kind","value":"slide"}),
    );
    server.ok(
        "settings_set",
        json!({"key":"video.transition_duration_ms","value":720}),
    );
    let global = frame(json!({}), 360);
    assert_eq!(global["transition"], "slide");
    assert_eq!(global["duration_ms"], 720);
    server.ok(
        "studio_transition_override",
        json!({"scene":"Second","duration_ms":415}),
    );
    let inherited = frame(json!({}), 200);
    assert_eq!(inherited["duration_ms"], 415);
    assert_eq!(inherited["transition"], "slide");
    let one_time = frame(json!({"transition":"cross_fade","duration_ms":200}), 100);
    assert_eq!(&pixels(&one_time)[..4], &[128, 0, 128, 255]);
    assert_eq!(frame(json!({}), 200)["duration_ms"], 415);
    assert_eq!(
        cli(
            &server,
            "--studio-transition-override",
            &[json!({"scene":"Second","transition":"fade","duration_ms":420}).to_string()]
        )["transition_override"]["duration_ms"],
        420
    );
    assert_eq!(
        cli(
            &server,
            "--studio-transition",
            &[json!({"scene":"Second"}).to_string()]
        )["duration_ms"],
        420
    );
}

#[test]
fn transition_stinger_reaches_recorded_video() {
    recorded_take(false);
}

#[test]
fn transition_automatic_rule_keeps_its_hold_timer_and_uses_the_destination_clip() {
    recorded_take(true);
}

fn recorded_take(automatic: bool) {
    use disc_library::media_pipeline::{color::yuv420p_to_rgb24, h264::BaselineH264Decoder, mp4};
    let server = Harness::start(if automatic {
        "transition-auto"
    } else {
        "transition-recording"
    });
    scenes(&server);
    server.ok(
        "settings_set",
        json!({"key":"output.container","value":"mov"}),
    );
    let path = server.data.join("sting.avi");
    overlay(&path);
    server.ok("studio_transition_override",json!({"scene":"Second","transition":"stinger","stinger_path":path,"point_ms":375,"duration_ms":1400}));
    server.ok(
        "capture_start",
        json!({"name":"scene_take","scene":"First"}),
    );
    let start = std::time::Instant::now();
    while server.ok("studio_status", json!({}))["capture"]["frames"]
        .as_u64()
        .unwrap_or(0)
        < 4
    {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "recorder did not start"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(server
        .fails(
            "studio_transition",
            json!({"scene":"Second","point_ms":9999})
        )
        .contains("9999"));
    if automatic {
        let profile = server.data.join("automatic.json");
        fs::write(
            &profile,
            json!({
                "format":"hotkey-macro-profile", "bindings":[], "macros":[],
                "rules":[{"scene":"Second","id":"opening","priority":1,
                    "hold_ms":350,"release_ms":100,
                    "trigger":{"kind":"scheduled_window","start":0,"end":0}}]
            })
            .to_string(),
        )
        .unwrap();
        server.ok(
            "hotkey_profile_load",
            json!({"path":profile,"persist":false}),
        );
        let started = std::time::Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(55));
            let state = server.ok("studio_status", json!({}));
            assert!(
                state["scene"]["transition_error"].is_null(),
                "{}",
                state["scene"]["transition_error"]
            );
            if state["scene"]["name"] == "Second" {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(8),
                "rule never fired"
            );
        }
        assert!(started.elapsed() >= Duration::from_millis(300));
    } else {
        let take = server.ok("studio_transition", json!({"scene":"Second"}));
        assert_eq!(take["duration_ms"], 1400);
    }
    std::thread::sleep(Duration::from_millis(1900));
    let finished = server.ok("capture_stop", json!({}));
    if automatic {
        let events = server.ok("studio_events", json!({}));
        assert_eq!(
            events["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|e| e["kind"] == "scene_rule_triggered")
                .count(),
            1
        );
    }
    let output = Path::new(finished["output"].as_str().unwrap());
    let video = mp4::read_tracks(output)
        .unwrap()
        .into_iter()
        .find(|t| t.is_video())
        .unwrap();
    let mut file = fs::File::open(output).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut colors = Vec::new();
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, &video, index).unwrap();
        let picture = decoder.decode_avcc_sample(&sample).unwrap();
        let rgb = yuv420p_to_rgb24(
            &picture.y,
            &picture.u,
            &picture.v,
            picture.width,
            picture.height,
        )
        .unwrap();
        let [r, g, b] = <[u8; 3]>::try_from(&rgb[..3]).unwrap();
        if b > 180 && r < 55 && g < 55 {
            colors.push("blue");
        }
        if g > 180 && r < 55 && b < 55 {
            colors.push("overlay");
        }
        if r > 180 && g < 55 && b < 55 {
            colors.push("red");
        }
    }
    colors.dedup();
    assert_eq!(colors, ["blue", "overlay", "red"]);
}
