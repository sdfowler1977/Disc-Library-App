//! Drive the shipped command and its authenticated loopback service. The input
//! is a lossless, position-coded movie with nonuniform timing and stereo sound.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
#[cfg(target_os = "linux")]
#[path = "support/pointer_display.rs"]
mod pointer_display;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc::decode_audio_with_rate,
    active_topology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{self, read_sample, read_tracks, AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags},
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use movie_rpc::{enable_mcp_settings, rpc_call, start_serve, tool_call};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

const OP: &str = "cursor_follow_capture";
const FLAG: &str = "--cursor-follow-capture";
const TIMES: [u32; 6] = [40, 80, 40, 40, 80, 40];

struct Case(PathBuf);

impl Case {
    fn new(label: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("pointer-{label}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let case = Self(dir);
        case.write_movie();
        fs::write(case.path("pointer.json"), json!({
            "displays":[{"x":-80,"y":-8,"width":80,"height":80},{"x":0,"y":-8,"width":80,"height":80}],
            "samples":[
                {"time_ms":0,"x":-80,"y":-8},
                {"time_ms":40,"x":-40,"y":32},
                {"time_ms":50,"x":-40,"y":32,"buttons":1},
                {"time_ms":60,"x":-40,"y":32},
                {"time_ms":120,"x":-36,"y":32},
                {"time_ms":160,"x":-1,"y":71},
                {"time_ms":200,"x":0,"y":32,"buttons":4},
                {"time_ms":280,"x":79,"y":71,"buttons":4}
            ]
        }).to_string()).unwrap();
        case
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write_movie(&self) {
        let mut cfg = H264EncoderConfig::new(160, 80, 25, 0);
        cfg.rate_control = RateControlMode::Lossless;
        let mut enc = RealH264Encoder::with_config(cfg);
        let cpu = active_topology(false);
        let tags = MediaTags {
            title: "Desktop tour".into(),
            ..Default::default()
        };
        let chapter = MarkerSpan {
            start_ms: 0,
            end_ms: 320,
            label: "Workspace".into(),
            kind: MarkerKind::Chapter,
        };
        let mut w =
            Mp4Writer::create(&self.path("screen.mp4"), 160, 80, 25, &tags, &[chapter]).unwrap();
        w.set_video_config(enc.avcc_record());
        w.set_picture_rate(1000, 40).unwrap();
        w.set_color_info(1, 1, 1, false);
        let sound = AacEncoder::new(48_000, 2, 192);
        let index = w.add_audio(AudioTrackSpec::aac(
            "Stereo",
            *b"fra",
            48_000,
            2,
            sound.audio_specific_config(),
        ));
        let mut config = sound.audio_specific_config().to_vec();
        config.extend_from_slice(&[0x56, 0xe5, 0x00]); // sync extension, SBR absent
        w.set_aac_config(index, &config).unwrap();
        w.set_audio_lead_ms(index, 4);
        w.set_audio_media_start(index, 192).unwrap();
        let chroma = vec![128; 80 * 40];
        let mut pts = 0;
        for (i, &interval) in TIMES.iter().enumerate() {
            let luma: Vec<_> = (0..160 * 80).map(|k| level(k % 160, k / 160, i)).collect();
            let frame = enc
                .try_encode_yuv420p(&cpu, &luma, &chroma, &chroma, pts, true)
                .unwrap()
                .0;
            w.write_video_sample(&frame.avcc_sample, true).unwrap();
            pts += u64::from(interval) * 1000;
        }
        w.set_video_durations(&TIMES).unwrap();
        let pcm: Vec<_> = (0..15 * 1024)
            .flat_map(|i| {
                let a =
                    ((i as f64 * std::f64::consts::TAU * 400.0 / 48_000.0).sin() * 8000.0) as i16;
                [a, -a]
            })
            .collect();
        for packet in sound.encode_pcm(&pcm, 0) {
            w.write_audio_sample_with_duration(index, &packet.data, packet.samples_per_channel)
                .unwrap();
        }
        w.finish().unwrap();
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("HOME", &self.0)
            .env("DISPLAY", "")
            .env("WAYLAND_DISPLAY", "")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent");
        command
    }

    fn request(&self, output: &str) -> Value {
        json!({"action":"replay","source":self.path("screen.mp4"),"pointer_track":self.path("pointer.json"),
            "output":self.path(output),"width":32,"height":32,"cursor":false,"click_highlights":false,"smoothing_ms":0})
    }

    fn run(&self, request: &Value) -> Value {
        let output = self
            .command()
            .args([FLAG, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn level(x: usize, y: usize, frame: usize) -> u8 {
    (30 + x + y / 4 + frame) as u8
}

fn decode(path: &Path) -> Vec<Vec<u8>> {
    let tracks = read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut f = File::open(path).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    (0..video.sizes.len())
        .map(|i| {
            let packet = read_sample(&mut f, video, i).unwrap();
            let pic = decoder.decode_avcc_sample(&packet).unwrap();
            assert_eq!(
                (pic.width, pic.height),
                (video.width as usize, video.height as usize)
            );
            pic.y
        })
        .collect()
}

fn assert_movie(case: &Case, name: &str) {
    let path = case.path(name);
    let frames = decode(&path);
    assert_eq!(frames.len(), TIMES.len());
    // Compare every decoded pixel to its location on the original desktop.
    for (i, (x, y)) in [(0, 0), (24, 24), (28, 24), (48, 48), (80, 24), (128, 48)]
        .into_iter()
        .enumerate()
    {
        for pixel in 0..32 * 32 {
            assert_eq!(
                frames[i][pixel],
                level(x + pixel % 32, y + pixel / 32, i),
                "frame {i}, pixel {pixel}"
            );
        }
    }
    let tracks = read_tracks(&path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.sample_durations, TIMES);
    assert_eq!(video.timescale, 1000);
    assert_eq!(video.color_nclx, Some((1, 1, 1, false)));
    assert_eq!(
        mp4::read_mp4_title(&path).unwrap().as_deref(),
        Some("Desktop tour")
    );
    assert_eq!(mp4::read_chapters(&path).unwrap()[0].label, "Workspace");
    let sound = |path: &Path| {
        let tracks = read_tracks(path).unwrap();
        let track = tracks.iter().find(|t| t.is_audio()).unwrap();
        let mut file = File::open(path).unwrap();
        let units: Vec<_> = (0..track.sizes.len())
            .map(|i| read_sample(&mut file, track, i).unwrap())
            .collect();
        let decoded = decode_audio_with_rate(&units, 2, 48_000).unwrap();
        assert!(!decoded.is_empty());
        assert_eq!(track.aac_config().len(), 5);
        (
            track.aac_config().to_vec(),
            track.language,
            track.sample_rate,
            track.channels,
            track.enabled,
            track.start_delay_ms,
            track.media_start,
            track.sample_durations.clone(),
            units,
        )
    };
    assert_eq!(sound(&path), sound(&case.path("screen.mp4")));
}

#[test]
fn cursor_follow_capture_cli_preserves_variable_timing_audio_and_every_cropped_pixel() {
    let case = Case::new("media");
    let report = case.run(&case.request("crop.mp4"));
    assert_eq!(report["display_switches"], 1);
    assert_eq!(report["moves"], 5);
    assert_eq!(report["clicks"], 2);
    assert_eq!(report["first_region"]["x"], -80);
    assert_eq!(report["last_region"]["x"], 48);
    assert_eq!(report["duration_ms"], 320.0);
    assert_eq!(
        report["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    assert_movie(&case, "crop.mp4");

    let mut request = case.request("explicit.mp4");
    request["workers"] = json!(37);
    let report = case.run(&request);
    assert_eq!(report["workers"], 37);
    assert_eq!(report["threads_used"], 37);
    assert_eq!(
        fs::read(case.path("explicit.mp4")).unwrap(),
        fs::read(case.path("crop.mp4")).unwrap()
    );
    let status = case
        .command()
        .args(["--settings-set", "memory_budget.mode=yolo"])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    let available = std::thread::available_parallelism().unwrap().get();
    let automatic = case.run(&case.request("auto.mp4"));
    assert_eq!(automatic["resource_mode"], "yolo");
    assert_eq!(automatic["workers"], available);
    assert_eq!(automatic["threads_used"], available.min(32 * 32));
    request["output"] = json!(case.path("single.mp4"));
    request["workers"] = json!(1);
    assert_eq!(case.run(&request)["threads_used"], 1);
    assert_movie(&case, "single.mp4");
}

#[test]
fn cursor_follow_capture_highlights_track_the_press_location_and_fade() {
    let case = Case::new("effects");
    let mut req = case.request("clicks.mp4");
    req["click_highlights"] = json!(true);
    req["click_ms"] = json!(100);
    req["click_radius"] = json!(10);
    req["click_thickness"] = json!(15);
    req["click_color"] = json!("#ffffff");
    req["right_color"] = json!("#000000");
    req["click_opacity"] = json!(1);
    case.run(&req);
    let frames = decode(&case.path("clicks.mp4"));
    // Short click at 50 ms is already released by the 120 ms frame.
    // The camera has moved 4 pixels to the right since the press.
    assert_eq!(frames[1][16 * 32 + 16], level(40, 40, 1));
    assert_eq!(
        frames[2][16 * 32 + 12],
        (f64::from(level(40, 40, 2)) * 0.7 + 235.0 * 0.3).round() as u8
    );
    assert_eq!(frames[2][16 * 32 + 22], level(50, 40, 2));
    assert_eq!(frames[4][16 * 32], 16);
    assert_eq!(frames[5][31 * 32 + 31], level(159, 79, 5));
    let mut req = case.request("arrow.mp4");
    req["cursor"] = json!(true);
    req["cursor_size"] = json!(12);
    req["halo"] = json!(true);
    req["halo_color"] = json!("ffffff");
    req["halo_radius"] = json!(5);
    req["halo_opacity"] = json!(1.0);
    case.run(&req);
    let frames = decode(&case.path("arrow.mp4"));
    assert_eq!(frames[1][16 * 32 + 16], 16);
    assert_eq!(frames[1][16 * 32 + 14], 235);
    assert_eq!(frames[1][16 * 32 + 10], level(34, 40, 1));
    assert_eq!(frames[5][31 * 32 + 31], 16);
}

#[test]
fn cursor_follow_capture_cli_settings_override_and_failure_are_local() {
    let case = Case::new("settings");
    let status = case
        .command()
        .args([
            "--settings-set",
            r#"cursor_follow_capture={"smoothing_ms":800,"workers":2,"cursor":true,"width":60}"#,
        ])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    let mut req = case.request("safe.mp4");
    let report = case.run(&req);
    assert_eq!(report["workers"], 2);
    assert_movie(&case, "safe.mp4");
    let original = fs::read(case.path("safe.mp4")).unwrap();
    req["overwrite"] = json!(true);
    for (field, bad) in [
        ("source", json!(case.path("missing.mp4"))),
        ("pointer_track", json!(case.path("missing.json"))),
        ("width", json!(0)),
        ("halo_opacity", json!(2)),
        ("click_color", json!("not rgb")),
        ("workers", json!(-1)),
        ("typo", json!(true)),
        ("output", req["source"].clone()),
    ] {
        let mut invalid = req.clone();
        invalid[field] = bad;
        let failure = case
            .command()
            .args([FLAG, &invalid.to_string()])
            .output()
            .unwrap();
        assert!(!failure.status.success(), "{field}");
        assert_eq!(original, fs::read(case.path("safe.mp4")).unwrap());
    }
    assert!(!fs::read_dir(&case.0)
        .unwrap()
        .flatten()
        .any(|p| p.file_name().to_string_lossy().contains(".tmp-")));
    req.as_object_mut().unwrap().remove("smoothing_ms");
    req["workers"] = json!(1);
    let report = case.run(&req);
    assert_eq!(report["smoothing_ms"], 800.0);
    assert_eq!(report["threads_used"], 1);
    let frames = decode(&case.path("safe.mp4"));
    assert_ne!(frames[2][0], level(28, 24, 2));
    assert_eq!(frames[4][0], level(80, 24, 4));
}

#[test]
fn cursor_follow_capture_served_rpc_isolates_invalid_input_and_recovers() {
    let case = Case::new("rpc");
    enable_mcp_settings(&case.0);
    let (_child, port, key) = start_serve(&case.0);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap()["inputSchema"];
    for field in [
        "pointer_track",
        "cursor",
        "smoothing_ms",
        "click_color",
        "audio_device",
        "workers",
    ] {
        assert!(schema["properties"][field].is_object(), "{field}");
    }
    let req = case.request("served.mp4");
    let report = tool_call(port, &key, OP, req.clone());
    assert_eq!(report["frames"], 6);
    assert_movie(&case, "served.mp4");
    let old = fs::read(case.path("served.mp4")).unwrap();
    let mut bad = req.clone();
    bad["pointer_track"] = json!(case.path("absent.json"));
    bad["overwrite"] = json!(true);
    let refused = rpc_call(port, &key, "tools/call", json!({"name":OP,"arguments":bad}));
    assert_eq!(refused["isError"], true, "{refused}");
    assert!(refused["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("pointer_track"));
    assert_eq!(old, fs::read(case.path("served.mp4")).unwrap());
    assert!(
        rpc_call(port, &key, "tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len()
            > 1
    );
    let next = tool_call(port, &key, OP, json!({"input":case.request("again.mp4")}));
    assert_eq!(next["audio_tracks"], 1);
    assert_movie(&case, "again.mp4");
}

#[test]
fn cursor_follow_capture_served_cancel_during_encoding_discards_staging() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    let case = Case::new("cancel");
    enable_mcp_settings(&case.0);
    let (_child, port, key) = start_serve(&case.0);
    let dest = case.path("recording.mov");
    let original = fs::read(case.path("screen.mp4")).unwrap();
    fs::write(&dest, &original).unwrap();
    let mut request = case.request("recording.mov");
    request["width"] = json!(1280);
    request["height"] = json!(720);
    request["codec"] = json!("png");
    request["overwrite"] = json!(true);
    request["workers"] = json!(1);
    let staged = || {
        fs::read_dir(&case.0).unwrap().flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .contains(".recording.mov.tmp-")
        })
    };
    std::thread::scope(|scope| {
        let call = scope.spawn(|| {
            rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":OP, "arguments":request}),
            )
        });
        // The shared helper assigns id 1. Wait for production to open the
        // destination stage so this cannot pass by cancelling a queued call.
        let deadline = Instant::now() + Duration::from_secs(30);
        while !staged() && !call.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(staged(), "the capture did not start writing");
        let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled",
            "params":{"requestId":1}})
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        let result = call.join().unwrap();
        assert_eq!(result["isError"], true, "{result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("cancelled"),
            "{result}"
        );
    });
    assert_eq!(original, fs::read(&dest).unwrap());
    assert!(!staged());
    assert_eq!(
        tool_call(port, &key, OP, case.request("recovered.mp4"))["frames"],
        6
    );
    assert_movie(&case, "recovered.mp4");
}

#[test]
fn cursor_follow_capture_ten_bit_odd_extent_and_smaller_monitor_preserve_precision() {
    let case = Case::new("precision");
    let color = ColorMetadata {
        primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
        full_range: false,
    };
    let enc =
        HevcPrecisionIntraEncoder::new(160, 80, (25, 1), 10, ChromaSubsampling::Yuv420, color)
            .unwrap();
    let source = case.path("deep.mp4");
    let mut writer = Mp4Writer::create(&source, 160, 80, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
    writer.set_color_info(9, 16, 9, false);
    for i in 0..6 {
        let pic = YuvPicture::new(
            160,
            80,
            10,
            ChromaSubsampling::Yuv420,
            color,
            vec![501 + i; 160 * 80],
            vec![513; 80 * 40],
            vec![515; 80 * 40],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&enc.encode_idr_hvcc(&pic).unwrap(), true)
            .unwrap();
    }
    writer.finish().unwrap();
    let mut req = case.request("deep-crop.mp4");
    req["source"] = json!(source);
    req["width"] = json!(91);
    req["height"] = json!(33);
    let report = case.run(&req);
    assert_eq!(report["bit_depth"], 10);
    assert_eq!(report["padded_frames"], 6);
    let out = case.path("deep-crop.mp4");
    let tracks = read_tracks(&out).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.color_nclx, Some((9, 16, 9, false)));
    let mut file = File::open(&out).unwrap();
    let samples: Vec<_> = (0..6)
        .map(|i| read_sample(&mut file, video, i).unwrap())
        .collect();
    let (w, h, decoded) = decode_hvcc_precision(&video.avcc_record, &samples).unwrap();
    assert_eq!((w, h), (91, 33));
    for (i, frame) in decoded.iter().enumerate() {
        assert_eq!(frame.bit_depth, 10);
        assert_eq!(frame.y[0], 64);
        assert_eq!(frame.y[5], 501 + i as u16);
        assert_eq!(frame.y[84], 501 + i as u16);
        assert_eq!(frame.y[85], 64);
    }
}

#[test]
fn cursor_follow_capture_preserves_straight_alpha_and_discards_a_late_frame_error() {
    let case = Case::new("alpha");
    let source = case.path("desktop.mov");
    let create = |truncate_last: bool| {
        let mut writer =
            Mp4Writer::create(&source, 160, 80, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        writer.set_video_sample_depth(64);
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_video_delay_ms(17).unwrap();
        for i in 0..3 {
            let mut argb = Vec::new();
            for p in 0..160 * 80u16 {
                for value in [p + i, 1001 + p, 32002 + i, 61591] {
                    argb.extend_from_slice(&value.to_be_bytes());
                }
            }
            if truncate_last && i == 2 {
                argb.truncate(8);
            }
            writer.write_video_sample(&argb, true).unwrap();
        }
        writer.finish().unwrap();
    };
    create(false);
    let mut request = case.request("result.mov");
    request["source"] = json!(source);
    request["width"] = json!(33);
    request["height"] = json!(29);
    let report = case.run(&request);
    assert_eq!(report["frames"], 3);
    assert_eq!(report["bit_depth"], 16);
    let output = case.path("result.mov");
    {
        let tracks = read_tracks(&output).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(video.start_delay_ms, 17);
        assert_eq!(video.codec, "png ");
        let mut file = File::open(&output).unwrap();
        for (i, (x, y)) in [(0, 0), (24, 26), (24, 26)].into_iter().enumerate() {
            let bytes = read_sample(&mut file, video, i).unwrap();
            let frame = disc_library::jpeg2000::image_io::decode_png(&bytes).unwrap();
            assert_eq!(
                (frame.width, frame.height, frame.components.len()),
                (33, 29, 4)
            );
            for k in 0..33 * 29 {
                let p = ((y + k / 33) * 160 + x + k % 33) as i64;
                let actual = [0, 1, 2, 3].map(|channel| frame.components[channel].samples[k]);
                assert_eq!(actual, [1001 + p, 32002 + i as i64, 61591, p + i as i64]);
            }
        }
    }
    let original = fs::read(&output).unwrap();
    create(true);
    request["overwrite"] = json!(true);
    let failed = case
        .command()
        .args([FLAG, &request.to_string()])
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("Truncated b64a"));
    assert_eq!(fs::read(&output).unwrap(), original);
    assert!(!fs::read_dir(&case.0)
        .unwrap()
        .flatten()
        .any(|entry| entry.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn cursor_follow_capture_docs_and_operations_widget_are_neutral_and_consistent() {
    use sha2::{Digest, Sha256};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let docs = fs::read_to_string(root.join("docs/pointer-capture.md"))
        .expect("read docs/pointer-capture.md");
    let lower = docs.to_ascii_lowercase();
    for forbidden in ["http://", "https://", "www.", "://"] {
        assert!(
            !lower.contains(forbidden),
            "docs/pointer-capture.md must not include external vendor or web links ({forbidden:?})"
        );
    }
    for required in [
        "# Cursor follow capture",
        "## Recording a desktop",
        "## Pointer appearance",
        "## Replay",
        "## Output and settings",
        "## Framing and overlay model",
        "smoothing_ms",
        "workers",
    ] {
        assert!(
            docs.contains(required),
            "docs/pointer-capture.md is missing expected section or field {required:?}"
        );
    }

    let raw_widget = fs::read_to_string(root.join("design/widgets/widget.disc-library.operations.dzv3"))
        .expect("read operations widget declaration");
    let mut doc: Value = serde_json::from_str(&raw_widget).expect("parse operations widget JSON");
    let controls = doc["controls"].as_object().expect("controls object");
    assert!(controls.contains_key(OP), "operations widget lost {OP}");
    assert!(controls.contains_key("kaleidoscope"), "operations widget lost kaleidoscope");
    let actions = controls[OP]["actions"].as_array().expect("actions array");
    for action in ["record", "replay", "displays"] {
        assert!(
            actions.iter().any(|entry| entry.as_str() == Some(action)),
            "operations widget missing action {action}"
        );
    }
    let declared = doc
        .as_object_mut()
        .unwrap()
        .remove("content_digest")
        .and_then(|v| v.as_str().map(str::to_owned))
        .expect("content_digest string");
    let computed = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&doc).unwrap().as_bytes())
    );
    assert_eq!(declared, computed, "operations widget content_digest mismatch");
}
