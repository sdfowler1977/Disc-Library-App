//! End-to-end verification for the Unified Studio GUI rework:
//! real recordings across Basic and Professional modes, all selectable
//! containers (standard MP4, crash-safe Hybrid MP4 with mid-recording kill
//! survivability, MKV, MOV, MPEG-TS, FLV, fMP4), real HEVC/FLAC/PCM/AC-3/AAC
//! codecs, container and payload checks, mode labels, --serve global mode
//! switching, solo audio gating, transitions, idle meters, and relocated binary.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Work(PathBuf);

impl Work {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dl-carbon-rework-{tag}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd
    }

    fn set_setting(&self, key: &str, val: &str) {
        let out = self
            .command()
            .args(["--settings-set", &format!("{key}={val}")])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "settings-set {key}={val} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn get_setting(&self, key: &str) -> Value {
        let out = self
            .command()
            .args(["--settings-get", key])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "settings-get {key} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn media_fixture_with_sound(&self, name: &str, luma: u8, freq_l: f64, freq_r: f64) -> PathBuf {
        let m2v = self.file(&format!("{name}_raw.m2v"));
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 96,
            height: 64,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 24,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        });
        fs::write(&m2v, bytes).unwrap();
        let wav = self.file(&format!("{name}_raw.wav"));
        write_stereo_wav(&wav, 6, freq_l, freq_r);
        let program = self.file(&format!("{name}.mp4"));
        let payload = json!({
            "source": m2v,
            "output": program,
            "media": true,
            "tracks": [{"source": m2v}, {"source": wav}]
        });
        let out = self
            .command()
            .args(["--studio-audio-mixer", &payload.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "studio-audio-mixer fixture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        program
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Server {
    child: Child,
    addr: String,
    key: String,
}

impl Server {
    fn start(work: &Work) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(line.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(work.file("server.key")).unwrap();
        Self { child, addr, key }
    }

    fn call_raw(&self, name: &str, arguments: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        })
        .to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let envelope: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.call_raw(name, arguments);
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn write_stereo_wav(path: &Path, seconds: u32, freq_l: f64, freq_r: f64) {
    let rate = 48_000u32;
    let channels = 2u16;
    let frames = rate * seconds;
    let data_bytes = frames * u32::from(channels) * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    wav.extend_from_slice(&(channels * 2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let t = f64::from(i) / f64::from(rate);
        let l = if freq_l > 0.0 {
            ((t * freq_l * std::f64::consts::TAU).sin() * 14_000.0) as i16
        } else {
            0
        };
        let r = if freq_r > 0.0 {
            ((t * freq_r * std::f64::consts::TAU).sin() * 14_000.0) as i16
        } else {
            0
        };
        wav.extend_from_slice(&l.to_le_bytes());
        wav.extend_from_slice(&r.to_le_bytes());
    }
    fs::write(path, wav).unwrap();
}

#[path = "support/media_oracle.rs"]
mod media_oracle;

fn is_etxtbsy(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::ExecutableFileBusy || err.raw_os_error() == Some(26)
}

fn output_retrying_etxtbsy(cmd: &mut Command) -> std::process::Output {
    for attempt in 0..30 {
        match cmd.output() {
            Ok(out) => return out,
            Err(e) if is_etxtbsy(&e) && attempt + 1 < 30 => {
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => panic!("failed to run command {cmd:?}: {e}"),
        }
    }
    unreachable!()
}

fn spawn_retrying_etxtbsy(cmd: &mut Command) -> Child {
    for attempt in 0..30 {
        match cmd.spawn() {
            Ok(child) => return child,
            Err(e) if is_etxtbsy(&e) && attempt + 1 < 30 => {
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => panic!("failed to spawn command {cmd:?}: {e}"),
        }
    }
    unreachable!()
}

// Exercise real window selection without recording the operator's desktop.
// Keep the window responsive while the recorder queries and captures it.
#[cfg(windows)]
fn capture_window(work: &Work, cmd: &mut Command) -> std::process::Output {
    use disc_os_ffi::platform_win as win;
    struct Fixture(isize);
    impl Drop for Fixture {
        fn drop(&mut self) {
            win::destroy_window(self.0);
        }
    }
    let hwnd = win::create_window(
        &win::wide("STATIC"), &win::wide("Studio capture fixture"),
        0x80c0_0001, // WS_POPUP | WS_CAPTION | SS_CENTER
        32, 32, 640, 360, 0, win::module_handle(),
    );
    assert_ne!(hwnd, 0, "create capture fixture");
    let _window = Fixture(hwnd);
    win::show_window(hwnd, 4); // SW_SHOWNOACTIVATE
    std::thread::scope(|scope| {
        let recording = scope.spawn(move || {
            work.set_setting("capture.source", &format!("window:{hwnd}"));
            output_retrying_etxtbsy(cmd)
        });
        let mut msg = win::Msg::default();
        while !recording.is_finished() {
            while win::peek_window_message(hwnd, &mut msg) {
                win::translate_message(&msg);
                win::dispatch_message(&msg);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        recording.join().unwrap()
    })
}

fn run_cli_screen_capture(work: &Work, out_path: &Path, extra_args: &[&str]) -> String {
    let bin = env!("CARGO_BIN_EXE_disc-library");
    let mut cmd = Command::new(bin);
    cmd.env("DISC_LIBRARY_DATA", &work.0);
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.args(extra_args);
    cmd.args(["--capture-test", out_path.to_str().unwrap(), "1"]);
    #[cfg(windows)]
    let out = capture_window(work, &mut cmd);
    #[cfg(not(windows))]
    let out = output_retrying_etxtbsy(&mut cmd);
    assert!(
        out.status.success(),
        "CLI screen capture failed (args={extra_args:?}): stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn basic_default_records_standard_mp4_and_professional_default_records_crash_safe_hybrid_mp4() {
    // The recorder can suffix the title with a timestamp and a collision
    // counter. Each recording has a fresh directory in this fixture.
    let live_mp4 = |start: Value, title: &str| {
        let dir = Path::new(start["output_directory"].as_str().unwrap());
        let files: Vec<_> = fs::read_dir(dir).unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|p| {
                p.extension().is_some_and(|ext| ext == "mp4")
                    && p.file_stem().unwrap().to_string_lossy().starts_with(title)
            })
            .collect();
        assert_eq!(files.len(), 1, "expected one live {title} recording in {dir:?}");
        files.into_iter().next().unwrap()
    };
    // 1. Basic Mode default -> standard MP4 via CLI screen capture.
    let basic_work = Work::new("basic-mp4");
    assert_eq!(basic_work.get_setting("capture.mode")["value"], "standard");
    assert_eq!(basic_work.get_setting("output.container")["value"], "mp4");

    let basic_target = basic_work.file("basic_default_capture.mp4");
    let receipt = run_cli_screen_capture(&basic_work, &basic_target, &[]);
    let saved_basic = basic_target;
    assert!(saved_basic.is_file(), "Basic capture file missing: {receipt}");
    let basic_bytes = fs::read(&saved_basic).unwrap();
    assert_eq!(&basic_bytes[4..8], b"ftyp");
    assert!(
        !basic_bytes.windows(4).any(|w| w == b"moof"),
        "Basic Mode standard MP4 must not contain moof fragments"
    );
    let probe_basic = media_oracle::describe(&saved_basic);
    let fmt_basic = probe_basic["format"]["format_name"].as_str().unwrap();
    assert!(fmt_basic.contains("mp4"), "unexpected basic format: {fmt_basic}");
    assert_eq!(probe_basic["streams"][0]["codec_name"], "h264");
    let dur_basic: f64 = probe_basic["format"]["duration"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        dur_basic > 0.2,
        "basic recording duration too short: {dur_basic}"
    );
    media_oracle::verify(&saved_basic);

    // 2. Professional Mode default -> Hybrid MP4 (fragmented during recording, standard MP4 on stop).
    let pro_work = Work::new("pro-hybrid");
    pro_work.set_setting("capture.mode", "professional");
    pro_work.set_setting("output.keyframe_interval_sec", "1");
    assert_eq!(pro_work.get_setting("output.container")["value"], "hybrid_mp4");

    let fixture_media = pro_work.media_fixture_with_sound("hybrid_src", 120, 440.0, 660.0);

    let server = Server::start(&pro_work);
    let status = server.call("studio_status", json!({}));
    assert_eq!(status["workspace"]["mode"], "professional");
    assert_eq!(status["workspace"]["container"], "hybrid_mp4");

    server.call("scene_new", json!({"name": "HybridScene", "width": 96, "height": 64}));
    server.call("source_switch", json!({"kind": "media", "id": fixture_media, "scene": "HybridScene"}));

    let start = server.call("capture_start", json!({"name": "hybrid_clean", "scene": "HybridScene"}));
    let live_path = live_mp4(start, "hybrid_clean");
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut saw_live_moof = false;
    while Instant::now() < deadline {
        if let Ok(live_bytes) = fs::read(&live_path) {
            if live_bytes.len() > 256
                && &live_bytes[4..8] == b"ftyp"
                && live_bytes.windows(4).any(|w| w == b"moof")
            {
                saw_live_moof = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    assert!(
        saw_live_moof,
        "Hybrid MP4 must write live durable moof fragments during recording"
    );

    let stopped = server.call("capture_stop", json!({}));
    let final_path = PathBuf::from(stopped["output"].as_str().unwrap());
    assert_eq!(final_path, live_path);
    let final_bytes = fs::read(&final_path).unwrap();
    assert_eq!(&final_bytes[4..8], b"ftyp");
    assert!(
        !final_bytes.windows(4).any(|w| w == b"moof"),
        "Hybrid MP4 must finalize to a standard indexed MP4 with no moof fragments on clean stop"
    );
    let probe_hybrid = media_oracle::describe(&final_path);
    let streams = probe_hybrid["streams"].as_array().unwrap();
    assert!(
        streams.iter().any(|s| s["codec_name"] == "h264"),
        "{probe_hybrid}"
    );
    assert!(
        streams.iter().any(|s| s["codec_name"] == "aac"),
        "{probe_hybrid}"
    );
    media_oracle::verify(&final_path);
    drop(server);

    // 3. Kill mid-recording: partial Hybrid MP4 must remain playable up to the last flushed fragment!
    let kill_work = Work::new("pro-hybrid-kill");
    kill_work.set_setting("capture.mode", "professional");
    kill_work.set_setting("output.keyframe_interval_sec", "1");
    let kill_media = kill_work.media_fixture_with_sound("kill_src", 150, 523.25, 783.99);

    let mut kill_server = Server::start(&kill_work);
    kill_server.call("scene_new", json!({"name": "KillScene", "width": 96, "height": 64}));
    kill_server.call("source_switch", json!({"kind": "media", "id": kill_media, "scene": "KillScene"}));
    let start = kill_server.call("capture_start", json!({"name": "hybrid_killed", "scene": "KillScene"}));
    let killed_file = live_mp4(start, "hybrid_killed");
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut flushed = false;
    while Instant::now() < deadline {
        if let Ok(bytes) = fs::read(&killed_file) {
            if bytes.windows(4).filter(|w| *w == b"moof").count() >= 1 && bytes.len() > 512 {
                flushed = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    assert!(flushed, "killed test never observed a flushed moof fragment");

    // Abruptly SIGKILL the server mid-recording without calling capture_stop!
    kill_server.child.kill().unwrap();
    let _ = kill_server.child.wait();

    let killed_bytes = fs::read(&killed_file).unwrap();
    assert!(killed_bytes.windows(4).any(|w| w == b"moof"));
    let probe_killed = media_oracle::describe(&killed_file);
    let k_streams = probe_killed["streams"].as_array().unwrap();
    assert!(
        k_streams.iter().any(|s| s["codec_name"] == "h264"),
        "killed Hybrid MP4 missing playable H.264 stream: {probe_killed}"
    );
    assert!(
        k_streams.iter().any(|s| s["codec_name"] == "aac"),
        "killed Hybrid MP4 missing playable AAC stream: {probe_killed}"
    );
    media_oracle::verify(&killed_file);
}

#[test]
fn all_selectable_containers_and_codecs_record_real_non_spoofed_media() {
    // Test MKV (with HEVC + FLAC), MOV (with HEVC + 24-bit PCM), MPEG-TS (with H.264 + AC-3),
    // FLV (with H.264 + AAC), and fMP4 (with H.264 + AAC) via real Studio recordings,
    // plus CLI --capture-container mkv / mov / ts.
    let cases = [
        ("mkv", "hevc", "flac", 16, "matroska", "hevc", "flac"),
        ("mov", "hevc", "pcm", 24, "mov", "hevc", "pcm_s24le"),
        ("ts", "h264", "ac3", 16, "mpegts", "h264", "ac3"),
        ("flv", "h264", "aac", 16, "flv", "h264", "aac"),
        ("fmp4", "h264", "aac", 16, "mp4", "h264", "aac"),
    ];

    for (container, v_enc, a_enc, bit_depth, expected_fmt, expected_v, expected_a) in cases {
        let work = Work::new(&format!("studio-{container}-{v_enc}-{a_enc}"));
        work.set_setting("capture.mode", "professional");
        work.set_setting("output.container", container);
        work.set_setting("output.video_encoder", v_enc);
        work.set_setting("output.audio_encoder", a_enc);
        work.set_setting("audio.bit_depth", &bit_depth.to_string());
        // This scene supplies its own stereo program. Keep unrelated host
        // microphone and desktop sounds out of the encoded reference mix.
        work.set_setting("audio.desktop_device_1", "Disabled");
        work.set_setting("audio.mic_device_1", "Disabled");
        work.set_setting("output.keyframe_interval_sec", "1");

        let media_src = work.media_fixture_with_sound("src", 110, 330.0, 550.0);

        let server = Server::start(&work);
        server.call("encode_profile", json!({"codec": v_enc, "preference": "software"}));
        server.call("scene_new", json!({"name": "ContainerScene", "width": 96, "height": 64}));
        server.call("source_switch", json!({"kind": "media", "id": media_src, "scene": "ContainerScene"}));

        let cap_name = format!("rec_{container}");
        server.call("capture_start", json!({"name": cap_name, "scene": "ContainerScene"}));
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 12 {
                break;
            }
            if st["capture"]["state"] == "finished" {
                let summary = server.call("capture_stop", json!({}));
                panic!("{container} recording ended before twelve frames: {summary}");
            }
            assert!(Instant::now() < deadline, "timeout waiting for frames in {container}: {st}");
            std::thread::sleep(Duration::from_millis(60));
        }
        let stopped = server.call("capture_stop", json!({}));
        let out_path = PathBuf::from(stopped["output"].as_str().unwrap());
        assert!(out_path.is_file(), "missing output for {container}: {stopped}");
        let bytes = fs::read(&out_path).unwrap();

        // Inspect real container magic bytes (zero spoofing).
        match container {
            "mkv" => {
                assert_eq!(out_path.extension().unwrap(), "mkv");
                assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3], "MKV missing EBML magic");
                assert!(bytes.windows(8).any(|w| w == b"matroska"), "MKV missing matroska doctype");
            }
            "mov" => {
                assert_eq!(out_path.extension().unwrap(), "mov");
                assert_eq!(&bytes[4..12], b"ftypqt  ", "MOV missing QuickTime ftyp qt  ");
                assert!(bytes.windows(4).any(|w| w == b"mhlr"), "MOV missing QuickTime mhlr");
            }
            "ts" => {
                assert_eq!(out_path.extension().unwrap(), "ts");
                assert_eq!(bytes.len() % 188, 0, "MPEG-TS must be 188-byte aligned");
                assert_eq!(bytes[0], 0x47, "MPEG-TS missing 0x47 sync byte");
                assert_eq!(bytes[188], 0x47, "MPEG-TS missing second packet 0x47 sync byte");
            }
            "flv" => {
                assert_eq!(out_path.extension().unwrap(), "flv");
                assert_eq!(&bytes[0..4], b"FLV\x01", "FLV missing FLV\\x01 header");
            }
            "fmp4" => {
                assert_eq!(out_path.extension().unwrap(), "mp4");
                assert_eq!(&bytes[4..8], b"ftyp");
                assert!(bytes.windows(4).any(|w| w == b"moof"), "fMP4 missing moof box");
            }
            _ => unreachable!(),
        }

        let probe = media_oracle::describe(&out_path);
        let fmt_name = probe["format"]["format_name"].as_str().unwrap();
        assert!(
            fmt_name.contains(expected_fmt),
            "container {container}: expected format containing {expected_fmt}, got {fmt_name}"
        );
        let streams = probe["streams"].as_array().unwrap();
        assert!(
            streams.iter().any(|s| s["codec_name"] == expected_v),
            "container {container}: expected video codec {expected_v}, got {streams:?}"
        );
        assert!(
            streams.iter().any(|s| s["codec_name"] == expected_a),
            "container {container}: expected audio codec {expected_a}, got {streams:?}"
        );
        media_oracle::verify(&out_path);
    }

    // Also verify CLI --capture-container writes real MKV, MOV, TS, and Hybrid MP4!
    for (cli_container, ext) in [("mkv", "mkv"), ("mov", "mov"), ("ts", "ts"), ("hybrid_mp4", "mp4")] {
        let work = Work::new(&format!("cli-{cli_container}"));
        let target = work.file(&format!("cli_out.{ext}"));
        let receipt = run_cli_screen_capture(
            &work,
            &target,
            &["--capture-container", cli_container],
        );
        let out_path = target;
        assert!(out_path.is_file(), "CLI capture missing for {cli_container}: {receipt}");
        assert_eq!(out_path.extension().unwrap(), ext);
        let bytes = fs::read(&out_path).unwrap();
        match cli_container {
            "mkv" => assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]),
            "mov" => assert_eq!(&bytes[4..12], b"ftypqt  "),
            "ts" => {
                assert_eq!(bytes[0], 0x47);
                assert_eq!(bytes.len() % 188, 0);
            }
            "hybrid_mp4" => {
                assert_eq!(&bytes[4..8], b"ftyp");
                assert!(!bytes.windows(4).any(|w| w == b"moof"));
            }
            _ => unreachable!(),
        }
        let probe = media_oracle::describe(&out_path);
        assert_eq!(probe["streams"][0]["codec_name"], "h264");
        media_oracle::verify(&out_path);
    }
}

#[test]
fn serve_mode_switch_persists_global_product_mode_reversibly() {
    let work = Work::new("serve-mode-switch");
    assert_eq!(work.get_setting("capture.mode")["value"], "standard");

    let server = Server::start(&work);
    let initial = server.call("studio_status", json!({}));
    assert_eq!(initial["workspace"]["mode"], "standard");
    assert_eq!(initial["workspace"]["container"], "mp4");

    // 1. Switch to Professional Mode via `studio_set_mode`.
    let set_pro = server.call("studio_set_mode", json!({"mode": "professional"}));
    assert_eq!(set_pro["mode"], "professional");
    assert_eq!(set_pro["container"], "hybrid_mp4");

    let pro_status = server.call("studio_status", json!({}));
    assert_eq!(pro_status["workspace"]["mode"], "professional");
    assert_eq!(pro_status["workspace"]["container"], "hybrid_mp4");
    assert_eq!(
        server.call("settings_get", json!({"key": "capture.mode"}))["value"],
        "professional"
    );
    assert_eq!(
        server.call("get_configuration", json!({}))["capture_mode"],
        "professional"
    );
    // Separate CLI process reading studio.json must also observe global professional mode!
    assert_eq!(work.get_setting("capture.mode")["value"], "professional");
    assert_eq!(work.get_setting("output.container")["value"], "hybrid_mp4");

    // 2. Reversible switch back to Standard Mode via `capture_studio_widgets` set_mode=basic (legacy alias).
    server.call(
        "capture_studio_widgets",
        json!({"commands": [{"command": "set_mode", "parameter": "basic"}]}),
    );
    let basic_status = server.call("studio_status", json!({}));
    assert_eq!(basic_status["workspace"]["mode"], "standard");
    assert_eq!(basic_status["workspace"]["container"], "mp4");
    assert_eq!(work.get_setting("capture.mode")["value"], "standard");
    assert_eq!(work.get_setting("output.container")["value"], "mp4");

    // 3. Switch back to Professional Mode via `capture_studio_widgets` set_mode=professional.
    server.call(
        "capture_studio_widgets",
        json!({"commands": [{"command": "set_mode", "parameter": "professional"}]}),
    );
    assert_eq!(
        server.call("studio_status", json!({}))["workspace"]["mode"],
        "professional"
    );
    assert_eq!(work.get_setting("capture.mode")["value"], "professional");

    // 4. Switch back to Standard Mode via `settings_set`.
    server.call("settings_set", json!({"key": "capture.mode", "value": "standard"}));
    assert_eq!(
        server.call("studio_status", json!({}))["workspace"]["mode"],
        "standard"
    );
    assert_eq!(work.get_setting("capture.mode")["value"], "standard");
    let widgets = server.call("capture_studio_widgets", json!({}));
    for id in ["widget.disc-library.capture-studio", "widget.disc-library.macro-pad"] {
        assert_eq!(widgets["state"][id]["mode"], "standard", "{id}");
    }
}

fn decode_stereo_pcm_rms(path: &Path) -> (f64, f64) {
    let samples = media_oracle::decoded(path).audio.remove(0);
    let pcm: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(
        pcm.len() >= 8 * 1024,
        "decoded PCM unexpectedly short ({} bytes)",
        pcm.len()
    );
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut count = 0usize;
    for frame in pcm.chunks_exact(8) {
        let l = f32::from_le_bytes(frame[0..4].try_into().unwrap()) as f64;
        let r = f32::from_le_bytes(frame[4..8].try_into().unwrap()) as f64;
        sum_l += l * l;
        sum_r += r * r;
        count += 1;
    }
    ((sum_l / count as f64).sqrt(), (sum_r / count as f64).sqrt())
}

#[test]
fn solo_gating_mutes_non_soloed_tracks_in_real_recorded_output() {
    let work = Work::new("solo-audio-gating");
    work.set_setting("capture.mode", "professional");
    work.set_setting("output.container", "mov");
    work.set_setting("output.audio_encoder", "pcm");

    // Tracks 1 through 3 are the program mix, microphone and desktop.
    // Track 4 carries a 440 Hz tone on Left channel ONLY; Track 5 carries a 1000 Hz tone on Right channel ONLY.
    let left_only = work.media_fixture_with_sound("left_track4", 100, 440.0, 0.0);
    let right_only = work.media_fixture_with_sound("right_track5", 140, 0.0, 1000.0);

    let server = Server::start(&work);
    server.call("scene_new", json!({"name": "SoloScene", "width": 96, "height": 64}));
    server.call(
        "source_switch",
        json!({"kind": "media", "id": left_only, "layer": "Track4Left", "scene": "SoloScene"}),
    );
    server.call(
        "source_switch",
        json!({"kind": "media", "id": right_only, "layer": "Track5Right", "scene": "SoloScene"}),
    );

    let record_clip = |clip_name: &str| -> PathBuf {
        server.call("capture_start", json!({"name": clip_name, "scene": "SoloScene"}));
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 18 {
                break;
            }
            assert!(Instant::now() < deadline, "timeout recording {clip_name}: {st}");
            std::thread::sleep(Duration::from_millis(60));
        }
        let stopped = server.call("capture_stop", json!({}));
        PathBuf::from(stopped["output"].as_str().unwrap())
    };

    // Baseline (no Solo): both Left (Track 4) and Right (Track 5) are present in recorded audio.
    let both_path = record_clip("both_unsoloed");
    let (both_l, both_r) = decode_stereo_pcm_rms(&both_path);
    assert!(
        both_l > 0.05 && both_r > 0.05,
        "unsoloed mix must contain both Track 4 (L={both_l}) and Track 5 (R={both_r})"
    );

    // Solo Track 4: Left channel stays active while Track 5 (Right channel) is gated to silence!
    let solo_res = server.call("audio_solo", json!({"track": 4, "solo": true}));
    assert_eq!(solo_res["solo"], true);
    let solo4_path = record_clip("solo_track4");
    let (solo4_l, solo4_r) = decode_stereo_pcm_rms(&solo4_path);
    assert!(
        solo4_l > 0.05 && solo4_r < 0.005,
        "Solo Track 4 must preserve Track 4 (L={solo4_l}) and gate Track 5 to silence (R={solo4_r})"
    );

    // Switch Solo to Track 5: Right channel is active while Track 4 (Left channel) is gated to silence!
    server.call("audio_solo", json!({"track": 4, "solo": false}));
    server.call("audio_solo", json!({"track": 5, "solo": true}));
    let solo5_path = record_clip("solo_track5");
    let (solo5_l, solo5_r) = decode_stereo_pcm_rms(&solo5_path);
    assert!(
        solo5_r > 0.05 && solo5_l < 0.005,
        "Solo Track 5 must preserve Track 5 (R={solo5_r}) and gate Track 4 to silence (L={solo5_l})"
    );
}

#[test]
fn scene_transition_renders_real_intermediate_blended_frames_in_recorded_video() {
    let work = Work::new("scene-transition-blend");
    work.set_setting("capture.mode", "professional");
    work.set_setting("output.container", "mp4");
    work.set_setting("video.transition_kind", "fade");
    work.set_setting("video.transition_duration_ms", "700");

    let server = Server::start(&work);
    server.call("scene_new", json!({"name": "SceneBlue", "width": 96, "height": 64}));
    server.call(
        "source_switch",
        json!({"kind": "color", "id": "0020dc", "layer": "BlueFill", "scene": "SceneBlue"}),
    );
    server.call("scene_new", json!({"name": "SceneRed", "width": 96, "height": 64}));
    server.call(
        "source_switch",
        json!({"kind": "color", "id": "dc2000", "layer": "RedFill", "scene": "SceneRed"}),
    );

    // Start on SceneBlue, record initial blue frames, then execute a 700 ms fade transition to SceneRed.
    server.call("scene_switch", json!({"scene": "SceneBlue", "transition": "cut", "duration_ms": 0}));
    server.call("capture_start", json!({"name": "fade_transition", "scene": "SceneBlue"}));

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = server.call("studio_status", json!({}));
        if st["capture"]["frames"].as_u64().unwrap_or(0) >= 6 {
            break;
        }
        assert!(Instant::now() < deadline, "timeout before transition");
        std::thread::sleep(Duration::from_millis(40));
    }

    let tr = server.call(
        "studio_transition",
        json!({"scene": "SceneRed", "transition": "fade", "duration_ms": 700}),
    );
    assert_eq!(tr["name"], "SceneRed");
    assert_eq!(tr["transition"], "fade");

    // Record through the 700 ms fade and into pure SceneRed frames.
    std::thread::sleep(Duration::from_millis(1150));
    let stopped = server.call("capture_stop", json!({}));
    let out_path = PathBuf::from(stopped["output"].as_str().unwrap());
    media_oracle::verify(&out_path);

    let raw: Vec<_> = media_oracle::decoded(&out_path)
        .video
        .iter()
        .flat_map(media_oracle::rgb)
        .collect();
    let frame_bytes = 96 * 64 * 3;
    assert!(raw.len() >= frame_bytes * 10);

    let mut blue_frames = 0usize;
    let mut blended_frames = 0usize;
    let mut red_frames = 0usize;
    let mut means = Vec::new();
    for frame in raw.chunks_exact(frame_bytes) {
        let mut r_sum = 0u64;
        let mut b_sum = 0u64;
        let px_count = (96 * 64) as u64;
        for px in frame.chunks_exact(3) {
            r_sum += u64::from(px[0]);
            b_sum += u64::from(px[2]);
        }
        let r_avg = (r_sum / px_count) as u8;
        let b_avg = (b_sum / px_count) as u8;
        means.push((r_avg, b_avg));
        if b_avg > 150 && r_avg < 45 {
            blue_frames += 1;
        } else if r_avg > 150 && b_avg < 45 {
            red_frames += 1;
        } else if r_avg >= 45 && b_avg >= 45 {
            blended_frames += 1;
        }
    }
    assert!(
        blue_frames >= 2 && blended_frames >= 3 && red_frames >= 2,
        "expected pure blue -> >=3 intermediate blended fade frames -> pure red; got blue={blue_frames}, blended={blended_frames}, red={red_frames}, means={means:?}"
    );
}

#[test]
fn operational_settings_change_real_output_idle_meters_are_zero_and_mixer_is_uncapped() {
    let work = Work::new("operational-settings-and-idle");
    work.set_setting("capture.mode", "professional");
    work.set_setting("studio.audio_tracks", "80");
    work.set_setting("studio.track_page", "100");
    work.set_setting("video.output_width", "160");
    work.set_setting("video.output_height", "120");
    work.set_setting("audio.channels", "mono");
    work.set_setting("nle.interchange_format", "all");
    work.set_setting("nle.timecode_source", "zero_start");
    work.set_setting("nle.audio_track_layout", "six_track_iso");
    work.set_setting("nle.proxy_enabled", "true");
    work.set_setting("nle.proxy_resolution", "quarter");
    work.set_setting("vhs.tbc_enabled", "true");
    work.set_setting("vhs.deinterlace_mode", "bob");
    work.set_setting("studio.snapping_enabled", "true");
    work.set_setting("studio.snap_distance_px", "12");

    let server = Server::start(&work);

    // 1. Idle readouts are strictly 0.0 (never fixed 0.78 / 0.34 or synthetic) and mixer is uncapped (>64 tracks).
    let idle_status = server.call("studio_status", json!({"track_offset": 0}));
    assert!(
        idle_status["metrics"].is_null(),
        "idle studio_status must report null live signal metrics, got {}",
        idle_status["metrics"]
    );
    let tracks = idle_status["audio_tracks"].as_array().unwrap();
    assert_eq!(
        tracks.len(),
        80,
        "mixer must return all 80 configured tracks without a 64-track cap"
    );
    assert_eq!(idle_status["track_count"], 80);
    for tr in tracks {
        assert_eq!(tr["level"].as_f64().unwrap(), 0.0, "idle track level must be 0.0: {tr}");
        assert_eq!(tr["peak"].as_f64().unwrap(), 0.0, "idle track peak must be 0.0: {tr}");
    }

    // 2. Record with scaled 160x120 output, mono audio, VHS TBC/bob deinterlace, NLE sidecars (EDL + FCPXML + AAF), and proxy MP4.
    let src_media = work.media_fixture_with_sound("op_src", 130, 440.0, 880.0);
    server.call("scene_new", json!({"name": "OpScene", "width": 96, "height": 64}));
    server.call("source_switch", json!({"kind": "media", "id": src_media, "layer": "MediaLayer", "scene": "OpScene"}));

    // Verify canvas guide snapping (`studio.snapping_enabled` + `studio.snap_distance_px`).
    let snapped = server.call(
        "layer_transform",
        json!({"scene": "OpScene", "layer": "MediaLayer", "x": 7, "y": 9, "width": 96, "height": 64}),
    );
    assert_eq!(snapped["x"], 0, "x=7 within snap_distance_px=12 must snap to 0: {snapped}");
    assert_eq!(snapped["y"], 0, "y=9 within snap_distance_px=12 must snap to 0: {snapped}");
    assert_eq!(snapped["snapped"], true);
    server.call("settings_set", json!({"key": "studio.snapping_enabled", "value": "false"}));
    let unsnapped = server.call(
        "layer_transform",
        json!({"scene": "OpScene", "layer": "MediaLayer", "x": 7, "y": 9, "width": 96, "height": 64}),
    );
    assert_eq!((unsnapped["x"].as_i64(), unsnapped["y"].as_i64()), (Some(7), Some(9)));
    assert_eq!(unsnapped["snapped"], false);
    server.call("layer_transform", json!({"scene": "OpScene", "layer": "MediaLayer", "x": 0, "y": 0, "width": 96, "height": 64}));

    server.call("capture_start", json!({"name": "op_deliverable", "scene": "OpScene"}));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = server.call("studio_status", json!({}));
        if st["capture"]["frames"].as_u64().unwrap_or(0) >= 12 {
            break;
        }
        assert!(Instant::now() < deadline, "timeout waiting for op_deliverable frames");
        std::thread::sleep(Duration::from_millis(60));
    }
    let stopped = server.call("capture_stop", json!({}));
    let main_out = PathBuf::from(stopped["output"].as_str().unwrap());
    let probe = media_oracle::describe(&main_out);
    let streams = probe["streams"].as_array().unwrap();
    let v_stream = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    let a_stream = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
    assert_eq!(v_stream["width"], 160, "video.output_width must scale real recorded video");
    assert_eq!(v_stream["height"], 120, "video.output_height must scale real recorded video");
    assert_eq!(a_stream["channels"], 1, "audio.channels=mono must record real 1-channel audio");

    // Verify NLE interchange sidecars (.edl, .fcpxml, .aaf) and proxy clip were written and valid.
    let sidecars = stopped["interchange_files"]
        .as_array()
        .expect("interchange_files sidecars");
    assert_eq!(sidecars.len(), 3, "nle.interchange_format=all must emit EDL, FCPXML, and AAF");
    for s in sidecars {
        let p = PathBuf::from(s.as_str().unwrap());
        assert!(p.is_file() && fs::metadata(&p).unwrap().len() > 32, "empty sidecar {}", p.display());
        if p.extension().and_then(|e| e.to_str()) == Some("aaf") {
            let aaf = fs::read_to_string(&p).unwrap();
            assert!(aaf.contains("timecode_source=\"zero_start\""), "{aaf}");
            assert!(aaf.contains("timecode_start=\"00:00:00:00\""), "{aaf}");
            assert!(aaf.contains("audio_layout=\"six_track_iso\""), "{aaf}");
            assert!(aaf.contains("name=\"A6\""), "{aaf}");
        }
    }
    let proxy_path = PathBuf::from(
        stopped["proxy_output"]
            .as_str()
            .expect("proxy_output deliverable"),
    );
    assert!(proxy_path.is_file());
    media_oracle::verify(&proxy_path);
}

#[test]
fn mode_labels_neutral_settings_naming_and_relocated_binary_without_design() {
    // 1. Verify shipped declarations and product mode labels contain zero banned tokens.
    let forbidden_live = format!("{} {}", "live", "config");
    for (name, body) in [
        ("header", disc_library::studio_shell::STUDIO_HEADER_CHROME_SOURCE),
        ("pro", disc_library::studio_shell::PRO_STUDIO_WORKSPACE_SOURCE),
        ("settings_widget", disc_library::studio_shell::SETTINGS_STUDIO_JSON_SOURCE),
        ("studio_page", disc_library::studio_shell::STUDIO_PAGE_SOURCE),
        ("settings_page", disc_library::studio_shell::SETTINGS_PAGE_SOURCE),
    ] {
        let lower = body.to_ascii_lowercase();
        assert!(
            !lower.contains(&forbidden_live),
            "shipped declaration {name} must not contain banned phrase"
        );
        assert!(
            !body.contains("PRO STUDIO") && !body.contains("System Overrides"),
            "shipped declaration {name} must not contain regressed mode labels"
        );
    }
    assert!(disc_library::studio_shell::STUDIO_HEADER_CHROME_SOURCE.contains("\"Standard Mode\""));
    assert!(disc_library::studio_shell::STUDIO_HEADER_CHROME_SOURCE.contains("\"Professional Mode\""));

    // 2. Copy disc-library binary to an isolated temp folder with NO design/ directory beside it
    //    and run CLI, --serve, and GUI --snapshot from an empty working directory outside CARGO_MANIFEST_DIR.
    let reloc_root = Work::new("relocated-bin");
    let bin_dir = reloc_root.file("bin_isolated");
    let run_cwd = reloc_root.file("empty_cwd");
    let data_dir = reloc_root.file("data");
    let snap_dir = reloc_root.file("snaps");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&run_cwd).unwrap();
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&snap_dir).unwrap();
    let mut mcp_settings = [""; 11];
    mcp_settings[9] = "true";
    fs::write(data_dir.join("settings"), mcp_settings.join("\n")).unwrap();

    let src_bin = PathBuf::from(env!("CARGO_BIN_EXE_disc-library"));
    let reloc_bin = bin_dir.join(src_bin.file_name().unwrap());
    if fs::hard_link(&src_bin, &reloc_bin).is_err() {
        fs::copy(&src_bin, &reloc_bin).unwrap();
    }
    assert!(!bin_dir.join("design").exists());
    assert!(!run_cwd.join("design").exists());

    // 2a. Relocated CLI succeeds.
    let mut cli_cmd = Command::new(&reloc_bin);
    cli_cmd
        .current_dir(&run_cwd)
        .env("DISC_LIBRARY_DATA", &data_dir)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--settings-get", "capture.mode"]);
    let cli_out = output_retrying_etxtbsy(&mut cli_cmd);
    assert!(
        cli_out.status.success(),
        "relocated CLI failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert_eq!(parsed["value"], "standard");

    // 2b. Relocated --serve succeeds and configures distinct Preview + Program scenes.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut srv_cmd = Command::new(&reloc_bin);
    srv_cmd
        .current_dir(&run_cwd)
        .env("DISC_LIBRARY_DATA", &data_dir)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped());
    let srv_child = spawn_retrying_etxtbsy(&mut srv_cmd);
    let mut srv = Server {
        child: srv_child,
        addr: format!("127.0.0.1:{port}"),
        key: String::new(),
    };
    let mut ready_line = String::new();
    BufReader::new(srv.child.stdout.take().unwrap())
        .read_line(&mut ready_line)
        .unwrap();
    assert_eq!(ready_line.trim(), format!("http://127.0.0.1:{port}/mcp"));
    srv.key = fs::read_to_string(data_dir.join("server.key")).unwrap();
    srv.call("studio_set_mode", json!({"mode": "professional"}));
    srv.call("scene_new", json!({"name": "PreviewAmber", "width": 640, "height": 360}));
    srv.call(
        "source_switch",
        json!({"kind": "color", "id": "c8741a", "layer": "AmberFill", "scene": "PreviewAmber"}),
    );
    srv.call("scene_new", json!({"name": "ProgramBlue", "width": 640, "height": 360}));
    srv.call(
        "source_switch",
        json!({"kind": "color", "id": "1c58a6", "layer": "BlueFill", "scene": "ProgramBlue"}),
    );
    drop(srv);

    // 2c. Relocated GUI --snapshot succeeds without design/ on disk,
    //     and renders real distinct Preview (Amber) and Program (Blue) monitor pictures.
    for screen in ["settings", "studio", "capture"] {
        let png = snap_dir.join(format!("{screen}.png"));
        let mut snap_cmd = Command::new(&reloc_bin);
        snap_cmd
            .current_dir(&run_cwd)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env_remove("XAUTHORITY")
            .args([
                "--snapshot",
                png.to_str().unwrap(),
                screen,
            ]);
        let snap_out = output_retrying_etxtbsy(&mut snap_cmd);
        assert!(
            snap_out.status.success(),
            "relocated GUI --snapshot {screen} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&snap_out.stdout),
            String::from_utf8_lossy(&snap_out.stderr)
        );
        assert!(
            png.is_file() && fs::metadata(&png).unwrap().len() > 4096,
            "relocated snapshot missing or empty: {}",
            png.display()
        );
    }

    let studio_png = snap_dir.join("studio.png");
    let (png_w, png_h, raw_png) = media_oracle::png(&studio_png);
    assert_eq!(raw_png.len(), png_w * png_h * 3);
    // Sample Preview monitor center (~18% x, ~25% y) and Program monitor center (~53% x, ~25% y).
    let sample_rgb = |nx: f64, ny: f64| -> [u8; 3] {
        let px = ((png_w as f64 * nx) as usize).min(png_w - 1);
        let py = ((png_h as f64 * ny) as usize).min(png_h - 1);
        let off = (py * png_w + px) * 3;
        [raw_png[off], raw_png[off + 1], raw_png[off + 2]]
    };
    let pvw_px = sample_rgb(0.18, 0.25);
    let pgm_px = sample_rgb(0.53, 0.25);
    assert!(
        pvw_px[0] > 160 && pvw_px[2] < 60,
        "Preview monitor must render real Amber preview scene frame, got RGB {pvw_px:?}"
    );
    assert!(
        pgm_px[2] > 130 && pgm_px[0] < 60,
        "Program monitor must render real Blue program scene frame, got RGB {pgm_px:?}"
    );
}

#[test]
fn basic_capture_preserves_wall_clock_duration_for_cfr_and_vfr() {
    for (timing, extra) in [("cfr", &["--capture-timing", "cfr"][..]), ("vfr", &["--capture-timing", "vfr"][..])] {
        let work = Work::new(&format!("timing-{timing}"));
        let target = work.file(&format!("capture_{timing}.mp4"));
        let receipt = run_cli_screen_capture(&work, &target, extra);
        assert!(target.is_file(), "{timing} capture missing: {receipt}");

        let probe = media_oracle::describe(&target);
        let dur: f64 = probe["format"]["duration"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (0.85..=2.5).contains(&dur),
            "{timing} 1s capture must preserve wall-clock duration, got {dur}s (receipt={receipt})"
        );
        let v_stream = probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["codec_type"] == "video")
            .unwrap();
        assert_eq!(v_stream["codec_name"], "h264");
        if timing == "cfr" {
            let nb_frames: u64 = v_stream["nb_frames"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            assert!(
                nb_frames >= 25,
                "CFR 1s capture at 30fps must emit held frames to cover wall time, got {nb_frames} frames (dur={dur}s)"
            );
        }
        media_oracle::verify(&target);
    }
}

#[test]
fn nle_all_discrete_exports_twelve_and_eighty_distinct_channels_end_to_end() {
    use disc_library::timeline_edl::{AudioChannel, Rational, Timeline, TrackKind};
    use std::collections::BTreeSet;

    for count in [12usize, 80usize] {
        let work = Work::new(&format!("nle-all-discrete-{count}"));
        work.set_setting("capture.mode", "professional");
        work.set_setting("studio.audio_tracks", &count.to_string());
        work.set_setting("nle.interchange_format", "all");
        work.set_setting("nle.audio_track_layout", "all_discrete");
        work.set_setting("nle.timecode_source", "zero_start");

        let src_media = work.media_fixture_with_sound("discrete_src", 120, 440.0, 660.0);
        let server = Server::start(&work);
        server.call("scene_new", json!({"name": "DiscreteScene", "width": 96, "height": 64}));
        server.call(
            "source_switch",
            json!({"kind": "media", "id": src_media, "scene": "DiscreteScene"}),
        );
        server.call(
            "capture_start",
            json!({"name": format!("discrete_{count}"), "scene": "DiscreteScene"}),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 6 {
                break;
            }
            assert!(Instant::now() < deadline, "timeout waiting for frames in discrete_{count}");
            std::thread::sleep(Duration::from_millis(60));
        }
        let stopped = server.call("capture_stop", json!({}));
        let sidecars = stopped["interchange_files"]
            .as_array()
            .expect("interchange_files sidecars");
        assert_eq!(sidecars.len(), 3);

        let mut saw_xml = false;
        let mut saw_edl = false;
        let mut saw_aaf = false;
        for s in sidecars {
            let path = PathBuf::from(s.as_str().unwrap());
            let body = fs::read_to_string(&path).unwrap();
            match path.extension().and_then(|e| e.to_str()) {
                Some("fcpxml") => {
                    saw_xml = true;
                    let tl = Timeline::from_xml(&body).unwrap();
                    let channels: Vec<AudioChannel> = tl
                        .tracks
                        .iter()
                        .filter_map(|t| match t.kind {
                            TrackKind::Audio(ch) => Some(ch),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(channels.len(), count);
                    let unique: BTreeSet<AudioChannel> = channels.iter().copied().collect();
                    assert_eq!(unique.len(), count);
                    let desigs: BTreeSet<String> = channels.iter().map(|c| c.designation()).collect();
                    assert_eq!(desigs.len(), count);
                }
                Some("edl") => {
                    saw_edl = true;
                    let tl = Timeline::from_edl_text(&body, Rational::from_int(30)).unwrap();
                    let channels: Vec<AudioChannel> = tl
                        .tracks
                        .iter()
                        .filter_map(|t| match t.kind {
                            TrackKind::Audio(ch) => Some(ch),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(channels.len(), count);
                    let unique: BTreeSet<AudioChannel> = channels.iter().copied().collect();
                    assert_eq!(unique.len(), count);
                }
                Some("aaf") => {
                    saw_aaf = true;
                    assert!(body.contains("audio_layout=\"all_discrete\""));
                    assert!(body.contains(&format!("name=\"A{count}\"")));
                }
                other => panic!("unexpected sidecar extension: {other:?}"),
            }
        }
        assert!(saw_xml && saw_edl && saw_aaf);
    }
}

#[test]
fn mpeg_ts_live_studio_recording_sustains_realtime_framerate() {
    let work = Work::new("studio-ts-regression-h264-ac3");
    work.set_setting("capture.mode", "professional");
    work.set_setting("output.container", "ts");
    work.set_setting("output.video_encoder", "h264");
    work.set_setting("output.audio_encoder", "ac3");
    work.set_setting("audio.bit_depth", "16");
    work.set_setting("output.keyframe_interval_sec", "1");

    let media_src = work.media_fixture_with_sound("src", 110, 330.0, 550.0);

    let server = Server::start(&work);
    server.call("encode_profile", json!({"codec": "h264", "preference": "software"}));
    server.call("scene_new", json!({"name": "TsScene", "width": 96, "height": 64}));
    server.call("source_switch", json!({"kind": "media", "id": media_src, "scene": "TsScene"}));

    server.call("capture_start", json!({"name": "rec_ts_regression", "scene": "TsScene"}));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = server.call("studio_status", json!({}));
        let frames = st["capture"]["frames"].as_u64().unwrap_or(0);
        if frames >= 12 {
            break;
        }
        assert_ne!(
            st["capture"]["state"].as_str(),
            Some("finished"),
            "capture finished early with {frames} frames in ts: {st}"
        );
        assert!(Instant::now() < deadline, "timeout waiting for frames in ts: {st}");
        std::thread::sleep(Duration::from_millis(60));
    }
    let stopped = server.call("capture_stop", json!({}));
    let out_path = PathBuf::from(stopped["output"].as_str().unwrap());
    assert!(out_path.is_file(), "missing output for ts: {stopped}");
    let bytes = fs::read(&out_path).unwrap();
    assert_eq!(out_path.extension().unwrap(), "ts");
    assert_eq!(bytes.len() % 188, 0, "MPEG-TS must be 188-byte aligned");
    assert_eq!(bytes[0], 0x47, "MPEG-TS missing 0x47 sync byte");
    assert_eq!(bytes[188], 0x47, "MPEG-TS missing second packet 0x47 sync byte");

    let kind = disc_library::media_pipeline::source::detect(&out_path)
        .expect("in-house source::detect failed on MPEG-TS recording");
    assert_eq!(
        kind,
        disc_library::media_pipeline::source::SourceKind::TransportStream,
        "ts: expected TransportStream container"
    );
    let info = disc_library::media_pipeline::source::probe(&out_path)
        .expect("in-house source::probe failed on MPEG-TS recording");
    assert_eq!(
        info.video,
        disc_library::media_pipeline::source::VIDEO_H264,
        "ts: expected h264 video stream, got {info:?}"
    );
    assert_eq!(
        info.audio,
        disc_library::media_pipeline::source::AUDIO_AC3,
        "ts: expected ac3 audio stream, got {info:?}"
    );
    assert_eq!(info.size, (96, 64), "ts: unexpected probed video dimensions");

    let mut demuxer = disc_library::media_pipeline::transport::TsDemuxer::open(&out_path)
        .expect("in-house TsDemuxer::open failed");
    assert_eq!(demuxer.packet_size(), 188, "ts: expected 188-byte TS packets");

    let mut h264_decoder =
        disc_library::media_pipeline::h264::AnnexBH264StreamDecoder::new(16);
    let mut ac3_decoder = disc_library::media_pipeline::ac3::Ac3StreamDecoder::new();
    let mut video_bytes = 0usize;
    let mut audio_bytes = 0usize;
    let mut decoded_video_frames = 0usize;
    let mut decoded_audio_samples = Vec::<f32>::new();

    while let Some(chunk) = demuxer
        .next_chunk()
        .expect("in-house TsDemuxer::next_chunk failed")
    {
        match chunk.codec {
            disc_library::media_pipeline::transport::Codec::H264 => {
                video_bytes += chunk.data.len();
                h264_decoder
                    .push(&chunk.data)
                    .expect("in-house H.264 stream decode failed");
                while let Some(frame) = h264_decoder.next_frame() {
                    assert_eq!(frame.width, 96, "ts: decoded frame width mismatch");
                    assert_eq!(frame.height, 64, "ts: decoded frame height mismatch");
                    assert_eq!(frame.y.len(), 96 * 64, "ts: decoded luma plane length mismatch");
                    decoded_video_frames += 1;
                }
            }
            disc_library::media_pipeline::transport::Codec::Ac3 => {
                audio_bytes += chunk.data.len();
                ac3_decoder
                    .decode_chunk(&chunk.data, &mut decoded_audio_samples)
                    .expect("in-house AC-3 stream decode failed");
            }
            _ => {}
        }
    }

    h264_decoder
        .finish()
        .expect("in-house H.264 decoder finish failed");
    while let Some(frame) = h264_decoder.next_frame() {
        assert_eq!(frame.width, 96, "ts: decoded frame width mismatch");
        assert_eq!(frame.height, 64, "ts: decoded frame height mismatch");
        assert_eq!(frame.y.len(), 96 * 64, "ts: decoded luma plane length mismatch");
        decoded_video_frames += 1;
    }
    ac3_decoder
        .finish()
        .expect("in-house AC-3 decoder finish failed");

    assert!(video_bytes > 0, "ts: demuxed no H.264 elementary stream bytes");
    assert!(audio_bytes > 0, "ts: demuxed no AC-3 elementary stream bytes");
    assert!(
        decoded_video_frames >= 12,
        "ts: expected at least 12 decoded H.264 frames, got {decoded_video_frames}"
    );
    assert!(
        ac3_decoder.sample_rate().is_some(),
        "ts: AC-3 decoder did not report sample rate"
    );
    assert!(
        ac3_decoder.channels().is_some_and(|ch| ch >= 1),
        "ts: AC-3 decoder did not report valid channel count"
    );
    assert!(
        !decoded_audio_samples.is_empty(),
        "ts: AC-3 decoder produced no audio samples"
    );
    assert!(
        decoded_audio_samples.iter().all(|s| s.is_finite()),
        "ts: decoded AC-3 samples contain non-finite values"
    );
}

#[derive(Debug)]
struct VerifiedFlvReport {
    has_video_flag: bool,
    has_audio_flag: bool,
    has_on_metadata: bool,
    metadata_duration_sec: Option<f64>,
    metadata_width: Option<f64>,
    metadata_height: Option<f64>,
    metadata_audio_codec_id: Option<f64>,
    metadata_audio_sample_rate: Option<f64>,
    metadata_stereo: Option<bool>,
    metadata_has_audio_track_map: bool,
    avc_sequence_headers: usize,
    video_width: usize,
    video_height: usize,
    video_keyframes: usize,
    video_frames_decoded: usize,
    video_mean_luma: f64,
    aac_sequence_headers: usize,
    aac_raw_frames: usize,
    aac_sample_rate: Option<u32>,
    aac_channels: Option<u16>,
    audio_header_bytes: Vec<u8>,
    enhanced_audio_tags: usize,
    audio_param_changes: usize,
    audio_rms_per_channel: Vec<f64>,
    total_media_tags: usize,
}

fn amf0_read_u16(buf: &[u8], pos: &mut usize) -> Option<u16> {
    let bytes = buf.get(*pos..*pos + 2)?;
    *pos += 2;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn amf0_read_string<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let len = usize::from(amf0_read_u16(buf, pos)?);
    let slice = buf.get(*pos..*pos + len)?;
    *pos += len;
    std::str::from_utf8(slice).ok()
}

fn amf0_skip_value(buf: &[u8], pos: &mut usize, depth: usize) -> Option<()> {
    if depth > 8 || *pos >= buf.len() {
        return None;
    }
    let marker = buf[*pos];
    *pos += 1;
    match marker {
        0x00 => {
            *pos = pos.checked_add(8)?;
            (*pos <= buf.len()).then_some(())
        }
        0x01 => {
            *pos = pos.checked_add(1)?;
            (*pos <= buf.len()).then_some(())
        }
        0x02 => {
            let len = usize::from(amf0_read_u16(buf, pos)?);
            *pos = pos.checked_add(len)?;
            (*pos <= buf.len()).then_some(())
        }
        0x03 => {
            loop {
                if buf.get(*pos..*pos + 3) == Some(&[0x00, 0x00, 0x09]) {
                    *pos += 3;
                    return Some(());
                }
                let _key = amf0_read_string(buf, pos)?;
                amf0_skip_value(buf, pos, depth + 1)?;
            }
        }
        0x05 | 0x06 => Some(()),
        0x08 => {
            *pos = pos.checked_add(4)?;
            if *pos > buf.len() {
                return None;
            }
            loop {
                if buf.get(*pos..*pos + 3) == Some(&[0x00, 0x00, 0x09]) {
                    *pos += 3;
                    return Some(());
                }
                let _key = amf0_read_string(buf, pos)?;
                amf0_skip_value(buf, pos, depth + 1)?;
            }
        }
        0x0A => {
            let raw = buf.get(*pos..*pos + 4)?;
            *pos += 4;
            let count = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            for _ in 0..count {
                amf0_skip_value(buf, pos, depth + 1)?;
            }
            Some(())
        }
        _ => None,
    }
}

fn parse_flv_on_metadata(payload: &[u8], report: &mut VerifiedFlvReport) {
    let mut pos = 0usize;
    if payload.get(pos) != Some(&0x02) {
        return;
    }
    pos += 1;
    let Some(name) = amf0_read_string(payload, &mut pos) else {
        return;
    };
    if name != "onMetaData" {
        return;
    }
    report.has_on_metadata = true;
    let Some(&marker) = payload.get(pos) else {
        return;
    };
    pos += 1;
    match marker {
        0x08 => {
            if pos + 4 > payload.len() {
                return;
            }
            pos += 4; // ECMA array count hint
        }
        0x03 => {}
        _ => return,
    }
    while pos + 3 <= payload.len() {
        if payload.get(pos..pos + 3) == Some(&[0x00, 0x00, 0x09]) {
            break;
        }
        let Some(key) = amf0_read_string(payload, &mut pos) else {
            break;
        };
        if key == "audioTrackIdInfoMap" {
            report.metadata_has_audio_track_map = true;
        }
        let Some(&val_marker) = payload.get(pos) else {
            break;
        };
        match (key, val_marker) {
            ("duration", 0x00) if pos + 9 <= payload.len() => {
                let raw: [u8; 8] = payload[pos + 1..pos + 9].try_into().unwrap();
                report.metadata_duration_sec = Some(f64::from_be_bytes(raw));
                pos += 9;
            }
            ("width", 0x00) if pos + 9 <= payload.len() => {
                let raw: [u8; 8] = payload[pos + 1..pos + 9].try_into().unwrap();
                report.metadata_width = Some(f64::from_be_bytes(raw));
                pos += 9;
            }
            ("height", 0x00) if pos + 9 <= payload.len() => {
                let raw: [u8; 8] = payload[pos + 1..pos + 9].try_into().unwrap();
                report.metadata_height = Some(f64::from_be_bytes(raw));
                pos += 9;
            }
            ("audiocodecid", 0x00) if pos + 9 <= payload.len() => {
                let raw: [u8; 8] = payload[pos + 1..pos + 9].try_into().unwrap();
                report.metadata_audio_codec_id = Some(f64::from_be_bytes(raw));
                pos += 9;
            }
            ("audiosamplerate", 0x00) if pos + 9 <= payload.len() => {
                let raw: [u8; 8] = payload[pos + 1..pos + 9].try_into().unwrap();
                report.metadata_audio_sample_rate = Some(f64::from_be_bytes(raw));
                pos += 9;
            }
            ("stereo", 0x01) if pos + 2 <= payload.len() => {
                report.metadata_stereo = Some(payload[pos + 1] != 0);
                pos += 2;
            }
            _ => {
                if amf0_skip_value(payload, &mut pos, 0).is_none() {
                    break;
                }
            }
        }
    }
}

fn verify_flv_h264_aac_in_house(work: &Work, path: &Path) -> VerifiedFlvReport {
    use disc_library::media_pipeline::{
        aac_lc::{validate_aac_lc_config, AacLcStreamDecoder},
        h264::{verify_avcc_sample_clean_with_len_size, BaselineH264Decoder},
        legacy::probe_flv,
        source::VIDEO_H264,
    };

    // Cross-check with Disc Library's built-in CLI output audit and FLV prober.
    let audit_out = work
        .command()
        .args(["--output-audit", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        audit_out.status.success(),
        "--output-audit failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let audit_json: Value = serde_json::from_slice(&audit_out.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid --output-audit JSON on {}: {e}; stdout={}",
            path.display(),
            String::from_utf8_lossy(&audit_out.stdout)
        )
    });
    assert_eq!(
        audit_json["container"], "flv",
        "expected FLV container from --output-audit: {audit_json}"
    );
    assert_eq!(
        audit_json["clean"], true,
        "FLV output audit reported findings: {audit_json}"
    );

    let probed = probe_flv(path)
        .unwrap_or_else(|e| panic!("in-house probe_flv failed on {}: {e}", path.display()));
    assert_eq!(
        probed.video, VIDEO_H264,
        "probe_flv must identify H.264 video in {}",
        path.display()
    );
    assert!(
        probed.size.0 > 0 && probed.size.1 > 0,
        "probe_flv must report valid dimensions for {}: {:?}",
        path.display(),
        probed.size
    );

    let bytes = fs::read(path).unwrap();
    assert!(
        bytes.len() >= 13 && &bytes[0..4] == b"FLV\x01",
        "invalid FLV header in {}",
        path.display()
    );
    let flags = bytes[4];
    assert_eq!(
        flags & !0x05,
        0,
        "FLV header has invalid reserved flag bits 0x{flags:02X}"
    );
    let data_offset = u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    assert!(
        data_offset >= 9 && data_offset + 4 <= bytes.len(),
        "FLV data_offset out of bounds: {data_offset}"
    );
    let leading_prev_size = u32::from_be_bytes([
        bytes[data_offset],
        bytes[data_offset + 1],
        bytes[data_offset + 2],
        bytes[data_offset + 3],
    ]);
    assert_eq!(leading_prev_size, 0, "FLV PreviousTagSize0 must be 0");

    let mut report = VerifiedFlvReport {
        has_video_flag: (flags & 0x01) != 0,
        has_audio_flag: (flags & 0x04) != 0,
        has_on_metadata: false,
        metadata_duration_sec: None,
        metadata_width: None,
        metadata_height: None,
        metadata_audio_codec_id: None,
        metadata_audio_sample_rate: None,
        metadata_stereo: None,
        metadata_has_audio_track_map: false,
        avc_sequence_headers: 0,
        video_width: 0,
        video_height: 0,
        video_keyframes: 0,
        video_frames_decoded: 0,
        video_mean_luma: 0.0,
        aac_sequence_headers: 0,
        aac_raw_frames: 0,
        aac_sample_rate: None,
        aac_channels: None,
        audio_header_bytes: Vec::new(),
        enhanced_audio_tags: 0,
        audio_param_changes: 0,
        audio_rms_per_channel: Vec::new(),
        total_media_tags: 0,
    };

    let mut pos = data_offset + 4;
    let mut nal_length_size = 4usize;
    let mut h264_dec: Option<BaselineH264Decoder> = None;
    let mut aac_dec: Option<AacLcStreamDecoder> = None;
    let mut decoded_pcm: Vec<f32> = Vec::new();
    let mut first_audio_hdr: Option<u8> = None;
    let mut luma_sum = 0.0f64;
    let mut last_video_ts: Option<u32> = None;
    let mut last_audio_ts: Option<u32> = None;

    while pos < bytes.len() {
        assert!(
            pos + 11 <= bytes.len(),
            "truncated FLV tag header at offset {pos} in {}",
            path.display()
        );
        let tag_type = bytes[pos];
        let data_size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | (bytes[pos + 3] as usize);
        let ts_ms = ((bytes[pos + 7] as u32) << 24)
            | ((bytes[pos + 4] as u32) << 16)
            | ((bytes[pos + 5] as u32) << 8)
            | (bytes[pos + 6] as u32);
        assert_eq!(
            &bytes[pos + 8..pos + 11],
            &[0, 0, 0],
            "FLV tag StreamID must be 0 at offset {pos}"
        );
        let payload_start = pos + 11;
        let payload_end = payload_start + data_size;
        assert!(
            payload_end + 4 <= bytes.len(),
            "truncated FLV tag payload at offset {pos} in {}",
            path.display()
        );
        let prev_size = u32::from_be_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]) as usize;
        assert_eq!(
            prev_size,
            11 + data_size,
            "FLV PreviousTagSize mismatch at offset {pos}"
        );
        let payload = &bytes[payload_start..payload_end];

        match tag_type {
            0x12 => {
                parse_flv_on_metadata(payload, &mut report);
            }
            0x09 => {
                assert!(
                    payload.len() >= 5,
                    "truncated FLV video tag payload ({} bytes) at offset {pos}",
                    payload.len()
                );
                let first = payload[0];
                let is_ex = (first & 0x80) != 0;
                let frame_type = (first >> 4) & 0x07;
                let codec_id = first & 0x0F;
                assert!(
                    !is_ex && codec_id == 7,
                    "expected standard FLV AVC video tag (codec_id=7), got 0x{first:02X}"
                );
                let avc_pkt_type = payload[1];
                match avc_pkt_type {
                    0 => {
                        let avcc = &payload[5..];
                        assert!(
                            avcc.len() >= 7 && avcc[0] == 1,
                            "invalid AVCDecoderConfigurationRecord in {}",
                            path.display()
                        );
                        nal_length_size = usize::from(avcc[4] & 0x03) + 1;
                        let dec = BaselineH264Decoder::from_avcc(avcc).unwrap_or_else(|e| {
                            panic!("in-house H.264 avcC parse failed on {}: {e}", path.display())
                        });
                        h264_dec = Some(dec);
                        report.avc_sequence_headers += 1;
                    }
                    1 => {
                        assert!(
                            frame_type == 1 || frame_type == 2,
                            "unexpected AVC frame_type {frame_type}"
                        );
                        if report.video_frames_decoded == 0 {
                            assert_eq!(
                                frame_type, 1,
                                "first coded FLV video frame must be an IDR keyframe"
                            );
                        }
                        if frame_type == 1 {
                            report.video_keyframes += 1;
                        }
                        if let Some(prev) = last_video_ts {
                            assert!(
                                ts_ms >= prev,
                                "non-monotonic FLV video timestamp: {ts_ms} < {prev}"
                            );
                        }
                        last_video_ts = Some(ts_ms);
                        let sample = &payload[5..];
                        assert!(!sample.is_empty(), "empty FLV AVC NALU payload");
                        verify_avcc_sample_clean_with_len_size(sample, nal_length_size)
                            .unwrap_or_else(|e| {
                                panic!("AVCC sample failed cleanliness check: {e}")
                            });
                        let dec = h264_dec
                            .as_mut()
                            .expect("AVC sequence header must precede video frames");
                        let frame = dec.decode_avcc_sample(sample).unwrap_or_else(|e| {
                            panic!(
                                "in-house H.264 decode failed on frame {} of {}: {e}",
                                report.video_frames_decoded,
                                path.display()
                            )
                        });
                        assert!(frame.width > 0 && frame.height > 0);
                        if report.video_width == 0 {
                            report.video_width = frame.width;
                            report.video_height = frame.height;
                        } else {
                            assert_eq!(
                                (frame.width, frame.height),
                                (report.video_width, report.video_height),
                                "decoded H.264 frame dimensions changed mid-stream"
                            );
                        }
                        let mean_y = frame.y.iter().map(|&v| f64::from(v)).sum::<f64>()
                            / frame.y.len().max(1) as f64;
                        luma_sum += mean_y;
                        report.video_frames_decoded += 1;
                        report.total_media_tags += 1;
                    }
                    2 => {}
                    other => panic!("unexpected FLV AVC packet type {other}"),
                }
            }
            0x08 => {
                assert!(!payload.is_empty(), "empty FLV audio tag at offset {pos}");
                let hdr = payload[0];
                if !report.audio_header_bytes.contains(&hdr) {
                    report.audio_header_bytes.push(hdr);
                }
                let sound_format = hdr >> 4;
                if sound_format == 9 {
                    report.enhanced_audio_tags += 1;
                }
                // Standard FLV demuxers emit PARAM_CHANGE side data whenever audio tag
                // header parameters (SoundFormat/SoundRate/SoundSize/SoundType) change
                // mid-stream — such as when Enhanced FLV 0x95 tags interleave with 0xAF.
                if let Some(first_hdr) = first_audio_hdr {
                    if hdr != first_hdr {
                        report.audio_param_changes += 1;
                    }
                } else {
                    first_audio_hdr = Some(hdr);
                }
                match sound_format {
                    10 => {
                        assert!(payload.len() >= 2, "truncated FLV AAC tag");
                        match payload[1] {
                            0 => {
                                let (sr, ch) = validate_aac_lc_config(&payload[2..])
                                    .unwrap_or_else(|e| {
                                        panic!("invalid FLV AAC-LC AudioSpecificConfig: {e}")
                                    });
                                if let (Some(prev_sr), Some(prev_ch)) =
                                    (report.aac_sample_rate, report.aac_channels)
                                {
                                    if (prev_sr, prev_ch) != (sr, ch) {
                                        report.audio_param_changes += 1;
                                    }
                                }
                                assert_eq!(
                                    report.aac_raw_frames, 0,
                                    "mid-stream AAC sequence header triggers parameter change"
                                );
                                report.aac_sample_rate = Some(sr);
                                report.aac_channels = Some(ch);
                                report.aac_sequence_headers += 1;
                                aac_dec = Some(
                                    AacLcStreamDecoder::new(usize::from(ch), sr).unwrap_or_else(
                                        |e| panic!("in-house AAC-LC decoder init failed: {e}"),
                                    ),
                                );
                            }
                            1 => {
                                assert!(payload.len() > 2, "empty FLV AAC raw frame");
                                if let Some(prev) = last_audio_ts {
                                    assert!(
                                        ts_ms >= prev,
                                        "non-monotonic FLV audio timestamp: {ts_ms} < {prev}"
                                    );
                                }
                                last_audio_ts = Some(ts_ms);
                                let dec = aac_dec
                                    .as_mut()
                                    .expect("AAC sequence header must precede raw AAC frames");
                                dec.decode_frame(&payload[2..], &mut decoded_pcm)
                                    .unwrap_or_else(|e| {
                                        panic!(
                                            "in-house AAC-LC decode failed on frame {} of {}: {e}",
                                            report.aac_raw_frames,
                                            path.display()
                                        )
                                    });
                                report.aac_raw_frames += 1;
                                report.total_media_tags += 1;
                            }
                            other => panic!("unexpected FLV AAC packet type {other}"),
                        }
                    }
                    3 => {
                        // Linear PCM little-endian (if emitted by a capture path).
                        let pcm_bytes = &payload[1..];
                        assert!(
                            !pcm_bytes.is_empty() && pcm_bytes.len() % 2 == 0,
                            "invalid FLV PCM audio tag payload length {}",
                            pcm_bytes.len()
                        );
                        for chunk in pcm_bytes.chunks_exact(2) {
                            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                            decoded_pcm.push(f32::from(s) / 32768.0);
                        }
                        report.total_media_tags += 1;
                    }
                    other => {
                        panic!(
                            "unexpected FLV audio SoundFormat {other} (header 0x{hdr:02X}) in {}",
                            path.display()
                        );
                    }
                }
            }
            other => panic!("unexpected FLV tag type 0x{other:02X} at offset {pos}"),
        }

        pos = payload_end + 4;
    }

    assert_eq!(
        pos,
        bytes.len(),
        "FLV parser did not consume exact file length"
    );
    assert_eq!(
        (probed.size.0 as usize, probed.size.1 as usize),
        (report.video_width, report.video_height),
        "probe_flv dimensions must match decoded H.264 frame dimensions"
    );
    if report.video_frames_decoded > 0 {
        report.video_mean_luma = luma_sum / report.video_frames_decoded as f64;
    }
    if !decoded_pcm.is_empty() {
        assert!(
            decoded_pcm.iter().all(|s| s.is_finite()),
            "decoded FLV audio contains non-finite samples"
        );
        let ch = usize::from(report.aac_channels.unwrap_or_else(|| {
            if first_audio_hdr.is_some_and(|h| (h & 0x01) != 0) {
                2
            } else {
                1
            }
        }));
        let frames = decoded_pcm.len() / ch;
        assert!(frames > 0, "decoded FLV audio has zero sample frames");
        let mut sums = vec![0.0f64; ch];
        for frame in decoded_pcm.chunks_exact(ch) {
            for (c, &s) in frame.iter().enumerate() {
                sums[c] += f64::from(s) * f64::from(s);
            }
        }
        report.audio_rms_per_channel = sums
            .into_iter()
            .map(|sq| (sq / frames as f64).sqrt())
            .collect();
    }

    report
}

fn run_cli_screen_capture_product_only(
    work: &Work,
    out_path: &Path,
    extra_args: &[&str],
) -> String {
    let bin = env!("CARGO_BIN_EXE_disc-library");
    // Exercise the real CLI `--capture-test` path using only the product's own
    // native OS display capture (no Xvfb or any other third-party program).
    // Bound the grab to a small region via `capture.region` so software H.264
    // encoding stays fast and deterministic across desktop resolutions.
    work.set_setting("capture.region", "0,0,320,240");
    let mut cmd = Command::new(bin);
    cmd.env("DISC_LIBRARY_DATA", &work.0);
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.args(extra_args);
    cmd.args(["--capture-test", out_path.to_str().unwrap(), "1"]);
    #[cfg(windows)]
    let out = capture_window(work, &mut cmd);
    #[cfg(not(windows))]
    let out = output_retrying_etxtbsy(&mut cmd);
    assert!(
        out.status.success(),
        "CLI product-only screen capture failed (args={extra_args:?}): stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_product_output_audit(work: &Work, path: &Path) -> Value {
    let out = work
        .command()
        .args(["--output-audit", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "--output-audit failed on {}: stdout={} stderr={}",
        path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn flv_aac_recording_emits_no_param_change_and_isolates_scoped_failures() {
    let work = Work::new("flv-aac-no-param-change");
    // 0. Truthful settings contract before and after selecting FLV:
    //    default MP4 advertises speech_boost.enabled=true with no FLV notice;
    //    switching output.container=flv advertises speech_boost.enabled=false
    //    (built-in default) with an explicit FLV single-track compatibility notice.
    let mp4_boost = work.get_setting("speech_boost.enabled");
    assert_eq!(mp4_boost["value"], json!(true), "{mp4_boost}");
    assert_eq!(mp4_boost["default"], json!(true), "{mp4_boost}");
    assert!(
        mp4_boost.get("notice").is_none(),
        "non-FLV container should not carry FLV single-track notice: {mp4_boost}"
    );

    work.set_setting("capture.mode", "professional");
    work.set_setting("output.container", "flv");
    work.set_setting("output.video_encoder", "h264");
    work.set_setting("output.audio_encoder", "aac");
    work.set_setting("audio.bit_depth", "16");
    work.set_setting("output.keyframe_interval_sec", "1");

    let flv_boost = work.get_setting("speech_boost.enabled");
    assert_eq!(flv_boost["value"], json!(false), "{flv_boost}");
    assert_eq!(flv_boost["default"], json!(false), "{flv_boost}");
    assert_eq!(flv_boost["origin"], json!("built-in default"), "{flv_boost}");
    assert!(
        flv_boost["notice"]
            .as_str()
            .is_some_and(|n| n.contains("FLV")),
        "FLV default speech_boost.enabled must include truthful FLV notice: {flv_boost}"
    );

    let media_src = work.media_fixture_with_sound("flv_src", 115, 440.0, 660.0);
    let server = Server::start(&work);

    // Served RPC settings_get and studio_status must match the CLI contract truthfully.
    let rpc_boost = server.call("settings_get", json!({"key": "speech_boost.enabled"}));
    assert_eq!(rpc_boost["value"], json!(false), "{rpc_boost}");
    assert_eq!(rpc_boost["default"], json!(false), "{rpc_boost}");
    assert!(
        rpc_boost["notice"]
            .as_str()
            .is_some_and(|n| n.contains("FLV")),
        "served settings_get must include FLV notice: {rpc_boost}"
    );
    let status_before = server.call("studio_status", json!({}));
    assert_eq!(
        status_before["capture_settings"]["speech_boost_track_enabled"],
        json!(false),
        "{status_before}"
    );
    assert!(
        status_before["capture_settings"]["speech_boost_notice"]
            .as_str()
            .is_some_and(|n| n.contains("FLV")),
        "studio_status must include FLV speech_boost notice: {status_before}"
    );

    server.call("encode_profile", json!({"codec": "h264", "preference": "software"}));
    server.call("scene_new", json!({"name": "FlvScene", "width": 96, "height": 64}));
    server.call(
        "source_switch",
        json!({"kind": "media", "id": media_src, "scene": "FlvScene"}),
    );

    // 1. Scoped failure: invalid codec selection and missing-scene capture_start must fail
    //    cleanly via served RPC without wedging or degrading the server or unrelated workflows.
    let refused_codec = server.call_raw("encode_profile", json!({"codec": "vp8", "preference": "software"}));
    assert_eq!(
        refused_codec["isError"], true,
        "unsupported studio encode_profile codec must fail cleanly via served RPC: {refused_codec}"
    );
    let refused_start = server.call_raw("capture_start", json!({"name": "refused_missing", "scene": "NoSuchScene"}));
    assert_eq!(
        refused_start["isError"], true,
        "capture_start on a nonexistent scene must fail cleanly via served RPC: {refused_start}"
    );
    let unrelated_status = server.call("studio_status", json!({}));
    assert_eq!(
        unrelated_status["workspace"]["container"],
        json!("flv"),
        "scoped failures must leave studio_status healthy: {unrelated_status}"
    );

    // 2. Ordinary FLV H.264 + AAC recording immediately after the scoped failures must succeed.
    server.call("encode_profile", json!({"codec": "h264", "preference": "software"}));
    server.call("capture_start", json!({"name": "clean_flv_aac", "scene": "FlvScene"}));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = server.call("studio_status", json!({}));
        if st["capture"]["frames"].as_u64().unwrap_or(0) >= 14 {
            break;
        }
        assert!(Instant::now() < deadline, "timeout waiting for FLV frames: {st}");
        std::thread::sleep(Duration::from_millis(60));
    }
    let stopped = server.call("capture_stop", json!({}));
    let out_path = PathBuf::from(stopped["output"].as_str().unwrap());
    assert!(out_path.is_file(), "missing FLV output: {stopped}");

    let rpc_audit = run_product_output_audit(&work, &out_path);
    assert_eq!(rpc_audit["container"], json!("flv"), "{rpc_audit}");
    assert_eq!(rpc_audit["clean"], json!(true), "{rpc_audit}");

    // Verify FLV container, H.264 video, AAC-LC audio, and zero PARAM_CHANGE transitions in-house.
    let flv = verify_flv_h264_aac_in_house(&work, &out_path);
    assert!(
        flv.has_video_flag && flv.has_audio_flag,
        "expected both video and audio flags in FLV header: {flv:?}"
    );
    assert!(
        flv.has_on_metadata,
        "expected AMF0 onMetaData script tag in FLV: {flv:?}"
    );
    assert!(
        flv.metadata_duration_sec.is_some_and(|d| d > 0.0),
        "expected positive FLV metadata duration: {flv:?}"
    );
    assert_eq!(flv.metadata_width, Some(96.0));
    assert_eq!(flv.metadata_height, Some(64.0));
    assert_eq!(flv.metadata_audio_codec_id, Some(10.0));
    assert_eq!(flv.metadata_audio_sample_rate, Some(48_000.0));
    assert_eq!(flv.metadata_stereo, Some(true));
    assert!(
        !flv.metadata_has_audio_track_map,
        "default FLV AAC recording must not advertise Enhanced FLV audioTrackIdInfoMap: {flv:?}"
    );
    assert_eq!(flv.avc_sequence_headers, 1);
    assert_eq!((flv.video_width, flv.video_height), (96, 64));
    assert!(
        flv.video_keyframes >= 1 && flv.video_frames_decoded >= 14,
        "expected >=14 decoded H.264 frames with at least one keyframe: {flv:?}"
    );
    assert!(
        (60.0..=180.0).contains(&flv.video_mean_luma),
        "decoded FLV H.264 luma should reflect the 115-luma scene, got {:.2}",
        flv.video_mean_luma
    );
    assert_eq!(
        flv.enhanced_audio_tags, 0,
        "default FLV AAC recording must emit zero Enhanced FLV audio tags (0x95): {flv:?}"
    );
    assert_eq!(
        flv.audio_param_changes, 0,
        "FLV AAC stream must have zero audio header/config transitions (no PARAM_CHANGE): {flv:?}"
    );
    assert_eq!(
        flv.audio_header_bytes,
        vec![0xAF],
        "every FLV AAC audio tag must carry legacy 0xAF header: {flv:?}"
    );
    assert_eq!(flv.aac_sequence_headers, 1);
    assert!(
        flv.aac_raw_frames >= 10,
        "expected >=10 decoded AAC-LC audio frames: {flv:?}"
    );
    assert_eq!(flv.aac_sample_rate, Some(48_000));
    assert_eq!(flv.aac_channels, Some(2));
    assert_eq!(flv.audio_rms_per_channel.len(), 2);
    let (rms_l, rms_r) = (flv.audio_rms_per_channel[0], flv.audio_rms_per_channel[1]);
    assert!(
        rms_l > 0.05 && rms_r > 0.05,
        "decoded FLV AAC stereo audio must be real non-silent sound: L={rms_l}, R={rms_r}"
    );
    assert!(flv.total_media_tags >= 24);

    // 2b. Explicit speech_boost.enabled=true over served RPC updates settings_get and
    //     studio_status truthfully and enables Enhanced FLV multitrack recording when asked.
    let set_boost = server.call(
        "settings_set",
        json!({"key": "speech_boost.enabled", "value": true}),
    );
    assert_eq!(set_boost["value"], json!(true), "{set_boost}");
    assert!(
        set_boost["notice"]
            .as_str()
            .is_some_and(|n| n.contains("multitrack")),
        "explicit FLV speech_boost override must report multitrack notice: {set_boost}"
    );
    let rpc_boost_on = server.call("settings_get", json!({"key": "speech_boost.enabled"}));
    assert_eq!(rpc_boost_on["value"], json!(true), "{rpc_boost_on}");
    assert_eq!(rpc_boost_on["default"], json!(false), "{rpc_boost_on}");
    let status_on = server.call("studio_status", json!({}));
    assert_eq!(
        status_on["capture_settings"]["speech_boost_track_enabled"],
        json!(true),
        "{status_on}"
    );
    server.call("capture_start", json!({"name": "explicit_multitrack_flv", "scene": "FlvScene"}));
    let deadline_multi = Instant::now() + Duration::from_secs(10);
    loop {
        let st = server.call("studio_status", json!({}));
        if st["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
            break;
        }
        assert!(Instant::now() < deadline_multi, "timeout waiting for multitrack FLV frames: {st}");
        std::thread::sleep(Duration::from_millis(60));
    }
    let stopped_multi = server.call("capture_stop", json!({}));
    let multi_path = PathBuf::from(stopped_multi["output"].as_str().unwrap());
    let multi_bytes = fs::read(&multi_path).unwrap();
    assert!(
        multi_bytes.windows(12).any(|w| w == b"Speech Boost"),
        "explicit speech_boost.enabled=true on FLV must include the derived Speech Boost track"
    );
    drop(server);

    // 3. Verify CLI `--capture-container flv` (both settings inspection and real
    //    `--capture-test` capture) using ONLY product-owned capabilities — zero Xvfb,
    //    zero ffmpeg, zero ffprobe.
    let cli_work = Work::new("cli-flv-regression");
    let cli_boost_out = cli_work
        .command()
        .args(["--capture-container", "flv", "--settings-get", "speech_boost.enabled"])
        .output()
        .unwrap();
    assert!(
        cli_boost_out.status.success(),
        "--capture-container flv --settings-get failed: {}",
        String::from_utf8_lossy(&cli_boost_out.stderr)
    );
    let cli_boost: Value = serde_json::from_slice(&cli_boost_out.stdout).unwrap();
    assert_eq!(cli_boost["value"], json!(false), "{cli_boost}");
    assert_eq!(cli_boost["default"], json!(false), "{cli_boost}");
    assert!(
        cli_boost["notice"]
            .as_str()
            .is_some_and(|n| n.contains("FLV")),
        "CLI --capture-container flv must report FLV speech_boost notice: {cli_boost}"
    );

    let cli_target = cli_work.file("cli_flv.flv");
    let receipt = run_cli_screen_capture_product_only(
        &cli_work,
        &cli_target,
        &["--capture-container", "flv"],
    );
    assert!(cli_target.is_file(), "CLI FLV capture missing: {receipt}");
    let cli_audit = run_product_output_audit(&cli_work, &cli_target);
    assert_eq!(cli_audit["container"], json!("flv"), "{cli_audit}");
    assert_eq!(cli_audit["clean"], json!(true), "{cli_audit}");
    let cli_flv = verify_flv_h264_aac_in_house(&cli_work, &cli_target);
    assert!(cli_flv.has_video_flag, "CLI FLV must declare video: {cli_flv:?}");
    assert!(
        cli_flv.has_on_metadata && cli_flv.metadata_duration_sec.is_some_and(|d| d > 0.0),
        "CLI FLV must carry valid positive duration metadata: {cli_flv:?}"
    );
    assert!(
        !cli_flv.metadata_has_audio_track_map,
        "CLI FLV must not advertise Enhanced FLV multitrack map by default: {cli_flv:?}"
    );
    assert_eq!(cli_flv.avc_sequence_headers, 1);
    assert!(
        cli_flv.video_width > 0 && cli_flv.video_height > 0 && cli_flv.video_frames_decoded >= 1,
        "CLI FLV must decode H.264 video frames cleanly in-house: {cli_flv:?}"
    );
    assert_eq!(
        cli_flv.enhanced_audio_tags, 0,
        "CLI FLV must emit zero Enhanced FLV audio tags: {cli_flv:?}"
    );
    assert_eq!(
        cli_flv.audio_param_changes, 0,
        "CLI FLV must emit zero audio parameter changes: {cli_flv:?}"
    );
}

#[test]
fn webm_default_and_auto_capture_records_real_media_across_cli_basic_and_studio() {
    fn assert_real_webm_video(path: &Path, expected_codec_id: &str, expect_vorbis: bool) {
        assert!(path.is_file(), "expected WebM output file at {}", path.display());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("webm"));
        let bytes = fs::read(path).unwrap();
        // RFC 8794 Section 11.1: EBML Header Element ID is the 4-byte sequence 0x1A 0x45 0xDF 0xA3.
        assert!(
            bytes.len() >= 4,
            "WebM file shorter than 4-byte EBML header (RFC 8794): {} bytes",
            bytes.len()
        );
        assert_eq!(
            &bytes[0..4],
            &[0x1A, 0x45, 0xDF, 0xA3],
            "WebM missing EBML header: {}",
            path.display()
        );
        assert!(
            bytes.windows(4).any(|w| w == b"webm"),
            "WebM missing webm doctype: {}",
            path.display()
        );
        assert!(
            bytes.windows(expected_codec_id.len()).any(|w| w == expected_codec_id.as_bytes()),
            "WebM missing {expected_codec_id} track marker: {}",
            path.display()
        );
        if expect_vorbis {
            assert!(
                bytes.windows(8).any(|w| w == b"A_VORBIS"),
                "WebM missing A_VORBIS audio track marker: {}",
                path.display()
            );
        }
        let video_track = disc_library::media_pipeline::mkv::extract_mkv_video_any(path)
            .unwrap()
            .expect("WebM video track must parse");
        assert_eq!(video_track.codec_id, expected_codec_id);
        assert!(
            !video_track.packets.is_empty(),
            "WebM video track must contain encoded packets"
        );
        let probe = media_oracle::describe(path);
        let fmt_name = probe["format"]["format_name"].as_str().unwrap_or("");
        assert!(
            fmt_name.contains("webm"),
            "expected webm format_name, got {probe}"
        );
        let expected_name = match expected_codec_id {
            "V_VP8" => "vp8",
            "V_AV1" => "av1",
            other => other,
        };
        let streams = probe["streams"].as_array().unwrap();
        assert!(
            streams.iter().any(|s| s["codec_name"] == expected_name),
            "expected video codec {expected_name}, got {probe}"
        );
        if expect_vorbis {
            assert!(
                streams.iter().any(|s| s["codec_name"] == "vorbis"),
                "expected vorbis audio stream, got {probe}"
            );
        }
    }

    let run_capture_expect_fail = |work: &Work, args: &[&str]| -> String {
        let bin = env!("CARGO_BIN_EXE_disc-library");
        let mut cmd = Command::new(bin);
        cmd.env("DISC_LIBRARY_DATA", &work.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd.env("LIBVA_DRIVERS_PATH", "/nonexistent");
        cmd.args(args);
        let out = output_retrying_etxtbsy(&mut cmd);
        assert!(
            !out.status.success(),
            "expected capture failure for args={args:?}, stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    };

    // -------------------------------------------------------------------------
    // 1. Studio capture: default WebM (no codec), explicit "auto", explicit
    //    compatible ("vp8", "av1"), explicit incompatible ("h264", "hevc",
    //    and encode_profile h264) rejection + recovery, and MP4 continuity.
    // -------------------------------------------------------------------------
    let studio_work = Work::new("studio-webm-default-codec");
    studio_work.set_setting("capture.mode", "professional");
    studio_work.set_setting("output.container", "webm");
    // Keep unrelated host desktop/microphone audio out of the encoded mix;
    // the scene supplies its own real stereo tone fixture silently.
    studio_work.set_setting("audio.desktop_device_1", "Disabled");
    studio_work.set_setting("audio.mic_device_1", "Disabled");
    studio_work.set_setting("output.keyframe_interval_sec", "1");

    let media_src = studio_work.media_fixture_with_sound("webm_src", 120, 330.0, 550.0);
    let server = Server::start(&studio_work);
    server.call(
        "scene_new",
        json!({"name": "WebmScene", "width": 96, "height": 64}),
    );
    server.call(
        "source_switch",
        json!({"kind": "media", "id": media_src, "scene": "WebmScene"}),
    );

    let record_studio = |name: &str| -> PathBuf {
        server.call(
            "capture_start",
            json!({"name": name, "scene": "WebmScene"}),
        );
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
                break;
            }
            if st["capture"]["state"] == "finished" {
                let summary = server.call("capture_stop", json!({}));
                panic!("{name} ended before 8 frames: {summary}");
            }
            assert!(
                Instant::now() < deadline,
                "timeout waiting for Studio frames in {name}: {st}"
            );
            std::thread::sleep(Duration::from_millis(60));
        }
        let stopped = server.call("capture_stop", json!({}));
        PathBuf::from(stopped["output"].as_str().unwrap())
    };

    // 1a. Default WebM (output.video_encoder unset) -> VP8 + Vorbis.
    let studio_default = record_studio("studio_webm_default");
    assert_real_webm_video(&studio_default, "V_VP8", true);

    // 1b. Explicit output.video_encoder = "auto" -> VP8 + Vorbis.
    server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "auto"}),
    );
    let studio_auto = record_studio("studio_webm_auto");
    assert_real_webm_video(&studio_auto, "V_VP8", true);

    // 1c. Explicit compatible codecs on WebM ("vp8" and "av1") are preserved.
    server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "vp8"}),
    );
    let studio_vp8 = record_studio("studio_webm_explicit_vp8");
    assert_real_webm_video(&studio_vp8, "V_VP8", true);

    server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "av1"}),
    );
    let studio_av1 = record_studio("studio_webm_explicit_av1");
    assert_real_webm_video(&studio_av1, "V_AV1", true);

    // 1d. Explicit incompatible codecs ("h264" and "hevc") are rejected cleanly
    //     without creating output files.
    for bad in ["h264", "hevc"] {
        server.call(
            "settings_set",
            json!({"key": "output.video_encoder", "value": bad}),
        );
        let rejected = server.call_raw(
            "capture_start",
            json!({"name": format!("studio_webm_reject_{bad}"), "scene": "WebmScene"}),
        );
        assert_eq!(
            rejected["isError"], true,
            "Studio WebM must reject explicit {bad}: {rejected}"
        );
        let msg = rejected.to_string().to_ascii_lowercase();
        assert!(
            msg.contains("webm"),
            "Studio WebM refusal for {bad} must mention WebM: {rejected}"
        );
        let bad_file = studio_work
            .0
            .join("captures")
            .join(format!("studio_webm_reject_{bad}.webm"));
        assert!(
            !bad_file.exists(),
            "rejected Studio WebM ({bad}) must not create {}",
            bad_file.display()
        );
    }

    // 1e. Explicit encode_profile("h264") with unset output.video_encoder on WebM
    //     is also rejected; reverting output.video_encoder to "auto" recovers on
    //     the same server instance.
    let profile_work = Work::new("studio-webm-profile-h264");
    profile_work.set_setting("capture.mode", "professional");
    profile_work.set_setting("output.container", "webm");
    profile_work.set_setting("audio.desktop_device_1", "Disabled");
    profile_work.set_setting("audio.mic_device_1", "Disabled");
    profile_work.set_setting("output.keyframe_interval_sec", "1");
    let profile_src = profile_work.media_fixture_with_sound("webm_prof_src", 120, 330.0, 550.0);
    let profile_server = Server::start(&profile_work);
    profile_server.call(
        "scene_new",
        json!({"name": "ProfileScene", "width": 96, "height": 64}),
    );
    profile_server.call(
        "source_switch",
        json!({"kind": "media", "id": profile_src, "scene": "ProfileScene"}),
    );
    profile_server.call(
        "encode_profile",
        json!({"codec": "h264", "preference": "software"}),
    );
    let profile_rejected = profile_server.call_raw(
        "capture_start",
        json!({"name": "studio_webm_reject_profile", "scene": "ProfileScene"}),
    );
    assert_eq!(
        profile_rejected["isError"], true,
        "Studio WebM must reject explicit encode_profile h264: {profile_rejected}"
    );
    assert!(profile_rejected.to_string().to_ascii_lowercase().contains("webm"));
    assert!(
        !profile_work
            .0
            .join("captures")
            .join("studio_webm_reject_profile.webm")
            .exists(),
        "rejected Studio WebM from encode_profile must not leave partial output"
    );

    profile_server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "auto"}),
    );
    profile_server.call(
        "capture_start",
        json!({"name": "studio_webm_recovered", "scene": "ProfileScene"}),
    );
    let recover_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let st = profile_server.call("studio_status", json!({}));
        if st["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
            break;
        }
        assert!(
            Instant::now() < recover_deadline,
            "timeout waiting for recovered Studio WebM frames: {st}"
        );
        std::thread::sleep(Duration::from_millis(60));
    }
    let recovered_stopped = profile_server.call("capture_stop", json!({}));
    let studio_recovered = PathBuf::from(recovered_stopped["output"].as_str().unwrap());
    assert_real_webm_video(&studio_recovered, "V_VP8", true);

    // 1f. Other container continuity: switching to MP4 with auto still records H.264.
    server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "auto"}),
    );
    server.call(
        "settings_set",
        json!({"key": "output.container", "value": "mp4"}),
    );
    let studio_mp4 = record_studio("studio_mp4_after_webm");
    assert_eq!(studio_mp4.extension().and_then(|e| e.to_str()), Some("mp4"));
    let mp4_probe = media_oracle::describe(&studio_mp4);
    assert!(
        mp4_probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["codec_name"] == "h264"),
        "MP4 after WebM must still default to H.264: {mp4_probe}"
    );
    media_oracle::verify(&studio_mp4);

    // -------------------------------------------------------------------------
    // 2. CLI capture (`--capture-test`): default .webm, explicit "auto",
    //    explicit compatible "vp8", explicit incompatible "h264" refusal, and
    //    non-WebM MP4 continuity.
    // -------------------------------------------------------------------------
    let cli_default_work = Work::new("cli-webm-default");
    cli_default_work.set_setting("capture.region", "0,0,160,120");
    let cli_default_out = cli_default_work.file("cli_default.webm");
    let receipt = run_cli_screen_capture(&cli_default_work, &cli_default_out, &[]);
    assert!(
        cli_default_out.is_file(),
        "CLI default .webm capture missing: {receipt}"
    );
    assert_real_webm_video(&cli_default_out, "V_VP8", false);

    // 2b. CLI with output.container=webm + output.video_encoder=auto in studio.json.
    let cli_auto_work = Work::new("cli-webm-auto");
    cli_auto_work.set_setting("capture.region", "0,0,160,120");
    cli_auto_work.set_setting("output.container", "webm");
    cli_auto_work.set_setting("output.video_encoder", "auto");
    let cli_auto_out = cli_auto_work.file("cli_auto.webm");
    run_cli_screen_capture(&cli_auto_work, &cli_auto_out, &[]);
    assert_real_webm_video(&cli_auto_out, "V_VP8", false);

    // 2c. CLI explicit --capture-codec vp8 on .webm.
    let cli_vp8_out = cli_default_work.file("cli_explicit_vp8.webm");
    run_cli_screen_capture(
        &cli_default_work,
        &cli_vp8_out,
        &["--capture-container", "webm", "--capture-codec", "vp8"],
    );
    assert_real_webm_video(&cli_vp8_out, "V_VP8", false);

    // 2d. CLI explicit incompatible --capture-codec h264 on .webm is rejected with no file.
    let cli_bad_out = cli_default_work.file("cli_reject_h264.webm");
    let cli_err = run_capture_expect_fail(
        &cli_default_work,
        &[
            "--capture-container",
            "webm",
            "--capture-codec",
            "h264",
            "--capture-test",
            cli_bad_out.to_str().unwrap(),
            "1",
        ],
    );
    assert!(
        cli_err.to_ascii_lowercase().contains("webm"),
        "CLI incompatible WebM codec must mention WebM: {cli_err}"
    );
    assert!(!cli_bad_out.exists(), "rejected CLI WebM must not create file");

    // 2e. CLI with explicit output.video_encoder=h264 in studio.json rejects .webm,
    //     and --capture-codec auto overrides it back to VP8.
    let cli_reg_h264_work = Work::new("cli-webm-reg-h264");
    cli_reg_h264_work.set_setting("capture.region", "0,0,160,120");
    cli_reg_h264_work.set_setting("output.container", "webm");
    cli_reg_h264_work.set_setting("output.video_encoder", "h264");
    let cli_reg_bad = cli_reg_h264_work.file("cli_reg_reject.webm");
    let cli_reg_err = run_capture_expect_fail(
        &cli_reg_h264_work,
        &["--capture-test", cli_reg_bad.to_str().unwrap(), "1"],
    );
    assert!(
        cli_reg_err.to_ascii_lowercase().contains("webm"),
        "CLI registry h264 on WebM must mention WebM: {cli_reg_err}"
    );
    assert!(!cli_reg_bad.exists());

    let cli_reg_override = cli_reg_h264_work.file("cli_reg_auto_override.webm");
    run_cli_screen_capture(
        &cli_reg_h264_work,
        &cli_reg_override,
        &["--capture-codec", "auto"],
    );
    assert_real_webm_video(&cli_reg_override, "V_VP8", false);

    // 2f. CLI MP4 default stays H.264.
    let cli_mp4_out = cli_default_work.file("cli_default.mp4");
    run_cli_screen_capture(&cli_default_work, &cli_mp4_out, &[]);
    let cli_mp4_probe = media_oracle::describe(&cli_mp4_out);
    assert_eq!(cli_mp4_probe["streams"][0]["codec_name"], "h264");
    media_oracle::verify(&cli_mp4_out);

    // -------------------------------------------------------------------------
    // 3. Basic capture (`--capture-basic`): default WebM (no codec), explicit
    //    "auto", explicit compatible "vp8", and explicit incompatible "h264"
    //    refusal.
    // -------------------------------------------------------------------------
    let find_single_webm = |dir: &Path| -> PathBuf {
        let files: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("webm"))
            .collect();
        assert_eq!(
            files.len(),
            1,
            "expected one .webm recording in {}, found {files:?}",
            dir.display()
        );
        files.into_iter().next().unwrap()
    };

    for (tag, encoder_setting) in [
        ("basic-webm-default", None),
        ("basic-webm-auto", Some("auto")),
        ("basic-webm-explicit-vp8", Some("vp8")),
    ] {
        let bwork = Work::new(tag);
        bwork.set_setting("capture.mode", "standard");
        bwork.set_setting("cap.basic.auto_start", "false");
        bwork.set_setting("cap.basic.auto_stop", "false");
        bwork.set_setting("capture.region", "0,0,160,120");
        bwork.set_setting("output.container", "webm");
        if let Some(enc) = encoder_setting {
            bwork.set_setting("output.video_encoder", enc);
        }
        let out_dir = bwork.0.join("basic_out");
        fs::create_dir_all(&out_dir).unwrap();
        let bin = env!("CARGO_BIN_EXE_disc-library");
        let mut cmd = Command::new(bin);
        cmd.env("DISC_LIBRARY_DATA", &bwork.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd.env("LIBVA_DRIVERS_PATH", "/nonexistent");
        cmd.args([
            "--capture-basic",
            out_dir.to_str().unwrap(),
            "1",
            "--capture-fps",
            "15",
        ]);
        let out = output_retrying_etxtbsy(&mut cmd);
        assert!(
            out.status.success(),
            "Basic capture {tag} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let recorded = find_single_webm(&out_dir);
        assert_real_webm_video(&recorded, "V_VP8", false);
    }

    // 3b. Basic capture with explicit incompatible output.video_encoder=h264 rejects cleanly.
    let basic_bad_work = Work::new("basic-webm-reject-h264");
    basic_bad_work.set_setting("capture.mode", "standard");
    basic_bad_work.set_setting("cap.basic.auto_start", "false");
    basic_bad_work.set_setting("cap.basic.auto_stop", "false");
    basic_bad_work.set_setting("capture.region", "0,0,160,120");
    basic_bad_work.set_setting("output.container", "webm");
    basic_bad_work.set_setting("output.video_encoder", "h264");
    let basic_bad_dir = basic_bad_work.0.join("basic_bad_out");
    fs::create_dir_all(&basic_bad_dir).unwrap();
    let basic_err = run_capture_expect_fail(
        &basic_bad_work,
        &[
            "--capture-basic",
            basic_bad_dir.to_str().unwrap(),
            "1",
            "--capture-fps",
            "15",
        ],
    );
    assert!(
        basic_err.to_ascii_lowercase().contains("webm"),
        "Basic WebM refusal for explicit h264 must mention WebM: {basic_err}"
    );
    let leftover: Vec<_> = fs::read_dir(&basic_bad_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        leftover.is_empty(),
        "rejected Basic WebM must not leave partial files: {leftover:?}"
    );
}

#[test]
fn vp8_webm_readback_end_to_end_across_capture_rpc_and_readers() {
    let work = Work::new("vp8-webm-readback-e2e");
    work.set_setting("capture.mode", "professional");
    work.set_setting("output.container", "webm");
    // Silent test: disable host desktop/mic devices; scene supplies a real file-backed stereo tone.
    work.set_setting("audio.desktop_device_1", "Disabled");
    work.set_setting("audio.mic_device_1", "Disabled");
    work.set_setting("output.keyframe_interval_sec", "1");

    let media_src = work.media_fixture_with_sound("vp8_readback_src", 132, 330.0, 550.0);
    let server = Server::start(&work);
    server.call(
        "scene_new",
        json!({"name": "Vp8ReadbackScene", "width": 96, "height": 64}),
    );
    server.call(
        "source_switch",
        json!({"kind": "media", "id": media_src, "scene": "Vp8ReadbackScene"}),
    );

    let record_webm = |name: &str| -> PathBuf {
        server.call(
            "capture_start",
            json!({"name": name, "scene": "Vp8ReadbackScene"}),
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let st = server.call("studio_status", json!({}));
            let frames = st["capture"]["frames"].as_u64().unwrap_or(0);
            if frames >= 4 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for recorded frames on {name}: {st}"
            );
            std::thread::sleep(Duration::from_millis(60));
        }
        let stopped = server.call("capture_stop", json!({}));
        let out = PathBuf::from(
            stopped["output"]
                .as_str()
                .expect("capture_stop must return output path"),
        );
        assert!(out.is_file(), "expected recorded WebM at {}", out.display());
        assert_eq!(out.extension().and_then(|e| e.to_str()), Some("webm"));
        let raw = fs::read(&out).unwrap();
        assert!(raw.windows(5).any(|w| w == b"V_VP8"), "must carry V_VP8");
        assert!(raw.windows(8).any(|w| w == b"A_VORBIS"), "must carry A_VORBIS");
        out
    };

    // 1. Record default WebM (output.video_encoder unset) and explicit "auto" WebM.
    let default_webm = record_webm("vp8_readback_default");
    server.call(
        "settings_set",
        json!({"key": "output.video_encoder", "value": "auto"}),
    );
    let auto_webm = record_webm("vp8_readback_auto");

    // 2. Ordinary success: reopen and decode both recorded WebM files through product readers
    //    over the live served RPC server.
    for webm in [&default_webm, &auto_webm] {
        let src_str = webm.to_str().unwrap();

        // 2a. preview_media_io frame readback
        let preview = disc_library::preview_media_io::read_source_frame(
            webm,
            &disc_library::preview_media_io::FrameSelector {
                frame: Some(0),
                ..Default::default()
            },
            0,
        )
        .unwrap_or_else(|e| panic!("preview_media_io failed on {}: {e}", webm.display()));
        assert_eq!((preview.width, preview.height), (96, 64));
        assert_eq!(preview.media.codec, "vp8");
        assert!(preview.media.frame_count >= 4);

        // 2b. Served RPC color_scopes (exercises engine_cli + legacy_footage::matroska_video_packets)
        let scopes = server.call(
            "color_scopes",
            json!({
                "input": {
                    "action": "measure",
                    "source": src_str,
                    "scopes": "histogram",
                }
            }),
        );
        assert_eq!(scopes["action"], json!("measure"));
        assert_eq!(scopes["width"], json!(96));
        assert_eq!(scopes["height"], json!(64));
        assert!(
            scopes["frames"].as_u64().unwrap_or(0) >= 4,
            "color_scopes must decode VP8 WebM frames: {scopes}"
        );

        // 2c. Served RPC scene_cut (exercises scene_cut Matroska VP8 reader)
        let cuts = server.call(
            "scene_cut",
            json!({"action": "analyze", "source": src_str}),
        );
        assert!(
            cuts["frames"].as_u64().unwrap_or(0) >= 4,
            "scene_cut must decode VP8 WebM frames: {cuts}"
        );

        // 2d. Served RPC intro_credits_markers (exercises intro_credits_markers/detection.rs)
        let markers = server.call(
            "intro_credits_markers",
            json!({"action": "analyze", "source": src_str}),
        );
        assert_eq!(markers["operation"], json!("intro_credits_markers"));

        // 2e. Served RPC generation_loss_detection (exercises generation_loss/source.rs)
        let gen_loss = server.call(
            "generation_loss_detection",
            json!({"source": src_str}),
        );
        assert_eq!(gen_loss["codec"], json!("VP8"));
        assert!(gen_loss["frames"].as_u64().unwrap_or(0) >= 4);

        // 2f. Served RPC ad_breaks (exercises ad_breaks/media.rs)
        let breaks = server.call(
            "ad_breaks",
            json!({"action": "analyze", "source": src_str}),
        );
        assert!(
            breaks.get("duration_ms").is_some(),
            "ad_breaks analyze must decode VP8 WebM: {breaks}"
        );
    }

    // 2g. Served RPC ab_compare (exercises comparison/video.rs VP8 decoder)
    let cmp_out = work.file("vp8_compare.mp4");
    let cmp = server.call(
        "ab_compare",
        json!({
            "source": default_webm.to_str().unwrap(),
            "second": auto_webm.to_str().unwrap(),
            "output": cmp_out.to_str().unwrap(),
            "mode": "side_by_side",
        }),
    );
    assert!(
        cmp["metrics"]["frames_compared"].as_u64().unwrap_or(0) >= 1,
        "ab_compare must decode both VP8 WebM files: {cmp}"
    );
    assert!(cmp_out.is_file());

    // 3. Scoped failure: malformed V_VP8 WebM fails cleanly over served RPC without
    //    degrading the server or blocking subsequent valid VP8 or MP4 operations.
    let corrupt_webm = work.file("corrupt_vp8_rpc.webm");
    let track_spec = disc_library::media_pipeline::mkv::MkvTrackSpec {
        track_number: 1,
        codec_id: "V_VP8".to_owned(),
        codec_private: Vec::new(),
        language: *b"und",
        name: "Video".to_owned(),
        default_track: true,
        kind: disc_library::media_pipeline::mkv::MkvTrackKind::Video {
            width: 96,
            height: 64,
            default_duration_ns: 40_000_000,
            colour: Default::default(),
            bits_per_channel: 8,
        },
    };
    let mut cwriter = disc_library::media_pipeline::mkv::MkvWriter::create(
        &corrupt_webm,
        "corrupt",
        &[track_spec],
    )
    .unwrap();
    cwriter
        .write_block(1, 0, true, &[0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        .unwrap();
    cwriter.finish(Some(40)).unwrap();

    let bad_scopes = server.call_raw(
        "color_scopes",
        json!({
            "input": {
                "action": "measure",
                "source": corrupt_webm.to_str().unwrap(),
                "scopes": "histogram",
            }
        }),
    );
    assert_eq!(
        bad_scopes["isError"],
        json!(true),
        "corrupt VP8 WebM must return scoped error over RPC: {bad_scopes}"
    );

    // Server remains healthy: valid VP8 WebM and original H.264 MP4 still succeed cleanly.
    let ok_after_err = server.call(
        "color_scopes",
        json!({
            "input": {
                "action": "measure",
                "source": default_webm.to_str().unwrap(),
                "scopes": "histogram",
            }
        }),
    );
    assert_eq!(ok_after_err["width"], json!(96));
    let mp4_after_err = server.call(
        "scene_cut",
        json!({"action": "analyze", "source": media_src.to_str().unwrap()}),
    );
    assert!(mp4_after_err["frames"].as_u64().unwrap_or(0) >= 1);
}
