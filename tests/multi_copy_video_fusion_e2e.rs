//! Decode the published pictures and compare them to the clean signal. The
//! only child processes here are the product CLI and its own loopback server.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::MediaTags,
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use movie_rpc::*;
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
};

const OP: &str = "multi_copy_video_fusion";
const W: usize = 72;
const H: usize = 48;
const FRAMES: usize = 8;

fn dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("fusion-{name}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn signal(x: usize, y: usize, t: usize) -> u16 {
    let levels = [344, 640, 400, 590, 325, 620, 385, 660];
    let detail = (x * 7 + y * 13 + x * y / 3 + t * 17) % 128;
    levels[t] + detail as u16
}

fn movie(path: &Path, timeline: &[usize], shift: (i32, i32), damaged: bool, aux: bool) {
    let color = ColorMetadata {
        primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
        full_range: false,
    };
    let encoder =
        HevcPrecisionIntraEncoder::new(W, H, (25, 1), 10, ChromaSubsampling::Yuv420, color)
            .unwrap();
    let mut writer =
        Mp4Writer::create(path, W as u32, H as u32, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(25000, 1000).unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    writer.set_color_info(9, 16, 9, false);
    writer.set_hdr_boxes(vec![
        (*b"clli", vec![3, 232, 1, 144]),
        (*b"pasp", vec![0, 0, 0, 4, 0, 0, 0, 3]),
    ]);
    if aux {
        for (n, lang) in [*b"eng", *b"fra"].into_iter().enumerate() {
            let index = writer.add_audio(AudioTrackSpec::pcm(
                "Sound",
                lang,
                48000,
                1,
                PcmDepth::Bits24,
            ));
            writer.set_audio_lead_ms(index, n as u64 * 13);
            writer.set_audio_default(index, n == 0);
            let samples: Vec<_> = (0..48000 * timeline.len() / 25)
                .map(|i| ((i as f32) * (n + 1) as f32 * 0.05).sin() * 0.4)
                .collect();
            writer.write_pcm_samples(index, &samples).unwrap();
        }
        let sub = writer.add_text_subtitle(SubtitleTrackSpec {
            name: "Captions".into(),
            language_iso639_2: *b"fra",
            width: W as u32,
            height: H as u32,
            palette_yuv: [0; 64],
            enabled: true,
        });
        writer
            .write_subtitle_sample(sub, 0, 160, b"\x00\x05Hello")
            .unwrap();
    }
    for &t in timeline {
        let mut y = Vec::new();
        for row in 0..H {
            for col in 0..W {
                let x = (col as i32 - shift.0).clamp(0, W as i32 - 1) as usize;
                let r = (row as i32 - shift.1).clamp(0, H as i32 - 1) as usize;
                let drop = damaged && (t == 4 || ((22..36).contains(&x) && (10..26).contains(&r)));
                y.push(if drop { 64 } else { signal(x, r, t) });
            }
        }
        let frame = YuvPicture::new(
            W as u32,
            H as u32,
            10,
            ChromaSubsampling::Yuv420,
            color,
            y,
            vec![481; W * H / 4],
            vec![533; W * H / 4],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&encoder.encode_idr_hvcc(&frame).unwrap(), true)
            .unwrap();
    }
    let durations: Vec<_> = (0..timeline.len())
        .map(|i| if i % 2 == 0 { 980 } else { 1020 })
        .collect();
    writer.set_video_durations(&durations).unwrap();
    writer.finish().unwrap();
}

fn recording(dir: &Path) -> Value {
    let reference = dir.join("reference.mov");
    let later = dir.join("late.mov");
    let earlier = dir.join("early.mov");
    movie(&reference, &[0, 1, 2, 3, 4, 5, 6, 7], (0, 0), true, true);
    movie(&later, &[6, 0, 1, 2, 3, 4, 5, 6, 7], (3, -2), false, false);
    movie(&earlier, &[1, 2, 3, 4, 5, 6, 7], (-2, 1), false, false);
    json!({"copies":[later,reference,{"path":earlier,"weight":1.5}],"reference":2,
        "output":dir.join("restored.mov"),"workers":3,"mode":"repair","precision":"pixel",
        "temporal_radius":3,"spatial_radius":5,"sample_step":2,"local_radius":0})
}

fn inspect(dir: &Path, path: &Path) {
    let original = dir.join("reference.mov");
    let src = mp4::read_tracks(&original).unwrap();
    let actual = mp4::read_tracks(path).unwrap();
    assert_eq!(src.len(), 4);
    assert_eq!(actual.len(), src.len());
    let mut a = File::open(original).unwrap();
    let mut b = File::open(path).unwrap();
    for (before, after) in src.iter().zip(&actual) {
        assert_eq!(before.codec, after.codec);
        assert_eq!(before.sample_durations, after.sample_durations);
        assert_eq!(before.timescale, after.timescale);
        assert_eq!(before.composition_offsets, after.composition_offsets);
        assert_eq!(before.start_delay_ticks, after.start_delay_ticks);
        assert_eq!(before.media_start, after.media_start);
        assert_eq!(before.language, after.language);
        assert_eq!(before.enabled, after.enabled);
        if !after.is_video() {
            for i in 0..before.sizes.len() {
                assert_eq!(
                    mp4::read_sample(&mut a, before, i).unwrap(),
                    mp4::read_sample(&mut b, after, i).unwrap()
                );
            }
            continue;
        }
        assert_eq!(after.color_nclx, Some((9, 16, 9, false)));
        assert_eq!(after.hdr_boxes, before.hdr_boxes);
        let packets: Vec<_> = (0..FRAMES)
            .map(|i| mp4::read_sample(&mut b, after, i).unwrap())
            .collect();
        let (w, h, frames) = decode_hvcc_precision(&after.avcc_record, &packets).unwrap();
        assert_eq!((w, h, frames.len()), (W, H, FRAMES));
        for (t, frame) in frames.iter().enumerate() {
            assert_eq!(frame.bit_depth, 10);
            for row in 3..H - 3 {
                for col in 4..W - 4 {
                    assert_eq!(
                        frame.y[row * W + col],
                        signal(col, row, t),
                        "wrong sample at ({col},{row}) frame {t}"
                    );
                }
            }
        }
    }
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(args)
        .current_dir(dir)
        .env("DISC_LIBRARY_DATA", dir)
        .output()
        .unwrap()
}

fn cli(dir: &Path, request: &Value) -> Value {
    let out = run(
        dir,
        &["--multi-copy-video-fusion", "fuse", &request.to_string()],
    );
    assert!(
        out.status.success(),
        "{} / {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn cli_restores_shifted_damage_and_blank_frame_with_exact_timing_and_sound() {
    let dir = dir("cli");
    let mut request = recording(&dir);
    let result = cli(&dir, &request);
    assert_eq!(result["workers"], 3);
    assert_eq!(result["frames"], FRAMES);
    assert_eq!(result["copies"][0]["first_offset"], 1, "{result}");
    assert_eq!(result["copies"][2]["last_offset"], -1, "{result}");
    assert_eq!(result["copies"][0]["mean_shift_x"], 3.);
    assert_eq!(result["copies"][0]["mean_shift_y"], -2.);
    assert!(result["repaired_pixels"].as_u64().unwrap() > 3000);
    inspect(&dir, &dir.join("restored.mov"));
    let saved = fs::read(dir.join("restored.mov")).unwrap();
    assert!(
        !run(&dir, &["--multi-copy-video-fusion", &request.to_string()])
            .status
            .success()
    );
    assert_eq!(saved, fs::read(dir.join("restored.mov")).unwrap());
    request["output"] = json!(dir.join("serial.mov"));
    request["workers"] = json!(1);
    cli(&dir, &request);
    assert_eq!(saved, fs::read(dir.join("serial.mov")).unwrap());
}

#[test]
fn served_rpc_and_tool_call_recover_after_missing_copy_without_side_files() {
    let dir = dir("served");
    let mut request = recording(&dir);
    enable_mcp_settings(&dir);
    let (_child, port, key) = start_serve(&dir);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    assert_eq!(tool["inputSchema"]["properties"]["copies"]["minItems"], 2);
    let mut missing = request.clone();
    missing["copies"][0] = json!(dir.join("absent.mov"));
    let bad = rpc_reply(port, &key, OP, missing);
    assert!(
        bad["error"]["message"]
            .as_str()
            .unwrap()
            .contains("absent.mov"),
        "{bad}"
    );
    assert!(!dir.join("restored.mov").exists());
    assert_eq!(rpc_call(port, &key, "ping", json!({})), json!({}));
    let result = rpc_reply(port, &key, OP, request.clone());
    assert_eq!(result["result"]["supported_frames"], FRAMES, "{result}");
    inspect(&dir, &dir.join("restored.mov"));
    request["action"] = json!("analyze");
    request.as_object_mut().unwrap().remove("output");
    let report = tool_call(port, &key, OP, json!({"input":request}));
    assert_eq!(
        report["repaired_pixels"],
        result["result"]["repaired_pixels"]
    );
    assert!(
        tool_call(port, &key, "memory_budget", json!({"action":"status"}))["runtime"].is_object()
    );
    assert!(fs::read_dir(&dir).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
}

#[test]
fn settings_precedence_manual_alignment_and_uncapped_workers() {
    let dir = dir("settings");
    let mut request = recording(&dir);
    let set = run(
        &dir,
        &[
            "--settings-set",
            r#"multi_copy_video_fusion={"mode":"best","workers":11,"temporal_radius":0,"spatial_radius":0}"#,
        ],
    );
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    for bad in [
        r#"{"copies":["movie"]}"#,
        r#"{"tile_size":0}"#,
        r#"{"strength":2}"#,
        r#"{"surprise":1}"#,
    ] {
        assert!(!run(&dir, &["--settings-set", &format!("{OP}={bad}")])
            .status
            .success());
    }
    request["copies"][0] =
        json!({"path":dir.join("late.mov"),"offset_frames":1,"shift_x":3,"shift_y":-2});
    request["copies"][2] =
        json!({"path":dir.join("early.mov"),"offset_frames":-1,"shift_x":-2,"shift_y":1});
    for key in ["workers", "temporal_radius", "spatial_radius"] {
        request.as_object_mut().unwrap().remove(key);
    }
    let result = cli(&dir, &request);
    assert_eq!(result["workers"], 11);
    assert_eq!(result["mode"], "repair");
    inspect(&dir, &dir.join("restored.mov"));

    let saved = run(
        &dir,
        &["--settings-set", "multi_copy_video_fusion.workers=7"],
    );
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    request.as_object_mut().unwrap().remove("output");
    request.as_object_mut().unwrap().remove("mode");
    // An exacting sample threshold must not make quality scores non-finite.
    request["damage_threshold"] = json!(1e-300);
    let analyze = |value: &Value| -> Value {
        let out = run(
            &dir,
            &["--multi-copy-video-fusion", "analyze", &value.to_string()],
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let report = analyze(&request);
    assert_eq!(report["workers"], 7);
    assert_eq!(report["mode"], "best");
    for copy in report["copies"].as_array().unwrap() {
        assert!(copy["mean_quality"].as_f64().unwrap() > 0.);
    }
    request["workers"] = json!(2);
    assert_eq!(analyze(&request)["workers"], 2);
}

#[test]
fn failed_decode_bad_reference_and_nonoverlap_do_not_publish() {
    let dir = dir("invalid");
    let request = recording(&dir);
    let bad = dir.join("bad.mov");
    fs::write(&bad, b"not a movie").unwrap();
    for (key, value) in [
        ("copies", json!([dir.join("reference.mov"), bad])),
        (
            "copies",
            json!([{"path":dir.join("late.mov"),"offset_frames":-1000},dir.join("reference.mov")]),
        ),
        (
            "copies",
            json!([dir.join("reference.mov"),{"path":dir.join("late.mov"),"weight":0}]),
        ),
        ("reference", json!(4)),
        ("max_error", json!(0)),
        ("unexpected", json!(true)),
    ] {
        let mut broken = request.clone();
        broken[key] = value;
        let result = run(&dir, &["--multi-copy-video-fusion", &broken.to_string()]);
        assert!(!result.status.success(), "{broken}");
        if key == "max_error" || broken["copies"][0]["offset_frames"] == -1000 {
            let message = String::from_utf8_lossy(&result.stderr);
            assert!(message.contains("No overlapping"), "{message}");
        }
        assert!(!dir.join("restored.mov").exists());
        assert!(fs::read_dir(&dir).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp-")));
    }
}

fn alternating_noise(path: &Path, noisy: usize) {
    let mut writer = Mp4Writer::create(path, 32, 24, 30, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], vec![]);
    for (t, level) in [18000u16, 42000].into_iter().enumerate() {
        let mut pixels = Vec::new();
        for y in 0..24 {
            for x in 0..32 {
                let v = if t != noisy {
                    level
                } else if (x + y) % 2 == 0 {
                    level + 4000
                } else {
                    level - 4000
                };
                for value in [55555, v, v, v] {
                    pixels.extend(value.to_be_bytes());
                }
            }
        }
        writer.write_video_sample(&pixels, true).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn frame_weights_follow_changing_noise_and_preserve_sixteen_bit_alpha() {
    let dir = dir("weights");
    let a = dir.join("a.mov");
    let b = dir.join("b.mov");
    alternating_noise(&a, 0);
    alternating_noise(&b, 1);
    let output = dir.join("weighted.mov");
    let mut request = json!({"copies":[a,b],"output":output,
        "spatial_radius":0,"local_radius":0,"temporal_radius":0});
    let result = cli(&dir, &request);
    assert_eq!(result["mode"], "weighted");
    let automatic = std::thread::available_parallelism().unwrap().get();
    assert_eq!(result["workers"], automatic);
    let mut read = File::open(&output).unwrap();
    let track = &mp4::read_tracks(&output).unwrap()[0];
    assert_eq!(track.codec, "b64a");
    for (t, ideal) in [18000u16, 42000].into_iter().enumerate() {
        let samples = mp4::read_sample(&mut read, track, t).unwrap();
        assert_eq!(samples.len(), 32 * 24 * 8);
        for pixel in samples.chunks_exact(8) {
            assert_eq!(u16::from_be_bytes([pixel[0], pixel[1]]), 55555);
            for pair in pixel[2..].chunks_exact(2) {
                let actual = u16::from_be_bytes([pair[0], pair[1]]);
                // Even blending leaves an error of 2000. The cleaner frame
                // must dominate on both sides of the changeover.
                assert!(actual.abs_diff(ideal) < 1000, "{t}: {actual} / {ideal}");
            }
        }
    }
    request.as_object_mut().unwrap().remove("output");
    for workers in [0, automatic + 1] {
        request["workers"] = json!(workers);
        let response = run(
            &dir,
            &[
                "--yolo",
                "--multi-copy-video-fusion",
                "analyze",
                &request.to_string(),
            ],
        );
        assert!(
            response.status.success(),
            "{}",
            String::from_utf8_lossy(&response.stderr)
        );
        let result: Value = serde_json::from_slice(&response.stdout).unwrap();
        assert_eq!(
            result["workers"],
            if workers == 0 { automatic } else { workers }
        );
    }
}

#[test]
fn default_alignment_recovers_leading_loss_and_skips_an_inserted_picture() {
    let dir = dir("timing");
    let reference = dir.join("first.mov");
    let donor = dir.join("longer.mov");
    let output = dir.join("fixed.mov");
    let timeline = [4, 0, 1, 2, 3, 5, 6, 7];
    movie(&reference, &timeline, (0, 0), true, false);
    movie(&donor, &[4, 0, 1, 2, 6, 3, 5, 6, 7], (2, -1), false, false);
    let result = cli(&dir, &json!({"copies":[reference,donor], "output":output}));
    assert_eq!(result["copies"][1]["first_offset"], 0, "{result}");
    assert_eq!(result["copies"][1]["last_offset"], 1, "{result}");
    let video = &mp4::read_tracks(&output).unwrap()[0];
    let mut file = File::open(&output).unwrap();
    let packets: Vec<_> = (0..timeline.len())
        .map(|i| mp4::read_sample(&mut file, video, i).unwrap())
        .collect();
    let (_, _, frames) = decode_hvcc_precision(&video.avcc_record, &packets).unwrap();
    assert_eq!(frames.len(), timeline.len());
    for (i, frame) in frames.iter().enumerate() {
        let error = (11..25)
            .flat_map(|y| (23..35).map(move |x| (x, y)))
            .map(|(x, y)| u64::from(frame.y[y * W + x].abs_diff(signal(x, y, timeline[i]))))
            .sum::<u64>();
        assert!(error < 14 * 12 * 4, "frame {i} error {error}: {result}");
    }
}

#[test]
fn served_cancellation_after_staging_preserves_concurrent_destination() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    let dir = dir("cancel");
    let mut request = recording(&dir);
    request["sample_step"] = json!(1);
    request["spatial_radius"] = json!(20);
    request["workers"] = json!(1);
    enable_mcp_settings(&dir);
    let (_child, port, key) = start_serve(&dir);
    let output = dir.join("restored.mov");
    let staged = || {
        fs::read_dir(&dir).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".fusion")
        })
    };
    let reply = std::thread::scope(|scope| {
        let job = scope.spawn(|| {
            rpc_reply(
                port,
                &key,
                "tools/call",
                json!({"name":OP,"arguments":request}),
            )
        });
        let until = Instant::now() + Duration::from_secs(40);
        while !staged() && !job.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(staged(), "movie never entered rendering");
        fs::write(&output, b"independent writer").unwrap();
        let body =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
                .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        job.join().unwrap()
    });
    assert_eq!(reply["result"]["isError"], true, "{reply}");
    assert!(
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("cancelled"),
        "{reply}"
    );
    assert_eq!(fs::read(&output).unwrap(), b"independent writer");
    assert!(!staged());
    assert_eq!(rpc_call(port, &key, "ping", json!({})), json!({}));
}
