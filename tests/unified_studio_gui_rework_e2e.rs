//! End-to-end verification for the Unified Studio GUI rework:
//! real recordings across Basic and Professional modes, all selectable
//! containers (standard MP4, crash-safe Hybrid MP4 with mid-recording kill
//! survivability, MKV, MOV, MPEG-TS, FLV, fMP4), real HEVC/FLAC/PCM/AC-3/AAC
//! codecs, ffprobe/ffmpeg oracle checks, mode labels, --serve global mode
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

fn ffprobe_json(path: &Path) -> Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("ffprobe must be installed in test environment");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn assert_ffmpeg_decodes_cleanly(path: &Path) {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg must be installed in test environment");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.trim().is_empty(),
        "ffmpeg decode reported errors on {}: status={} stderr={stderr}",
        path.display(),
        out.status
    );
}

#[cfg(target_os = "linux")]
struct XvfbSession {
    child: Child,
    display: String,
}

#[cfg(target_os = "linux")]
impl XvfbSession {
    fn start(screen_spec: &str) -> Self {
        let mut child = Command::new("Xvfb")
            .args(["-displayfd", "1", "-noreset", "-screen", "0", screen_spec, "-nolisten", "tcp"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("Xvfb must be installed in test environment");
        let mut line = String::new();
        let read = BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap_or(0);
        let num = line.trim();
        if read == 0 || num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            let mut err_buf = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_buf);
            }
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "Xvfb failed to report a ready display (stdout={line:?}, stderr={err_buf})"
            );
        }
        Self {
            child,
            display: format!(":{num}"),
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for XvfbSession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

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
    #[cfg(target_os = "linux")]
    let xvfb = XvfbSession::start("640x360x24");
    let mut cmd = Command::new(bin);
    cmd.env("DISC_LIBRARY_DATA", &work.0);
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    #[cfg(target_os = "linux")]
    cmd.env("DISPLAY", &xvfb.display);
    cmd.env_remove("XAUTHORITY");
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
            .filter(|p| p.extension().is_some_and(|ext| ext == "mp4")
                && p.file_stem().unwrap().to_string_lossy().starts_with(title))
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
    let probe_basic = ffprobe_json(&saved_basic);
    let fmt_basic = probe_basic["format"]["format_name"].as_str().unwrap();
    assert!(fmt_basic.contains("mp4"), "unexpected basic format: {fmt_basic}");
    assert_eq!(probe_basic["streams"][0]["codec_name"], "h264");
    let dur_basic: f64 = probe_basic["format"]["duration"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(dur_basic > 0.2, "basic recording duration too short: {dur_basic}");
    assert_ffmpeg_decodes_cleanly(&saved_basic);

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
    let probe_hybrid = ffprobe_json(&final_path);
    let streams = probe_hybrid["streams"].as_array().unwrap();
    assert!(streams.iter().any(|s| s["codec_name"] == "h264"), "{probe_hybrid}");
    assert!(streams.iter().any(|s| s["codec_name"] == "aac"), "{probe_hybrid}");
    assert_ffmpeg_decodes_cleanly(&final_path);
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
    let probe_killed = ffprobe_json(&killed_file);
    let k_streams = probe_killed["streams"].as_array().unwrap();
    assert!(
        k_streams.iter().any(|s| s["codec_name"] == "h264"),
        "killed Hybrid MP4 missing playable H.264 stream: {probe_killed}"
    );
    assert!(
        k_streams.iter().any(|s| s["codec_name"] == "aac"),
        "killed Hybrid MP4 missing playable AAC stream: {probe_killed}"
    );
    assert_ffmpeg_decodes_cleanly(&killed_file);
}

#[test]
fn all_selectable_containers_and_codecs_record_real_non_spoofed_media() {
    // Test MKV (with HEVC + FLAC and VP9 + FLAC), MOV (with HEVC + 24-bit PCM),
    // MPEG-TS (with H.264 + AC-3), FLV (with H.264 + AAC), and fMP4 (with H.264 + AAC)
    // via real Studio recordings, plus CLI --capture-container mkv / mov / ts.
    let cases = [
        ("mkv", "hevc", "flac", 16, "matroska", "hevc", "flac"),
        ("mkv", "vp9", "flac", 16, "matroska", "vp9", "flac"),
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

        let probe = ffprobe_json(&out_path);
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
        assert_ffmpeg_decodes_cleanly(&out_path);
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
        let probe = ffprobe_json(&out_path);
        assert_eq!(probe["streams"][0]["codec_name"], "h264");
        assert_ffmpeg_decodes_cleanly(&out_path);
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
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-f", "f32le", "-"])
        .output()
        .expect("ffmpeg decode stereo f32le");
    assert!(
        out.status.success(),
        "ffmpeg pcm decode failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.len() >= 8 * 1024,
        "decoded PCM unexpectedly short ({} bytes)",
        out.stdout.len()
    );
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut count = 0usize;
    for frame in out.stdout.chunks_exact(8) {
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
    assert_ffmpeg_decodes_cleanly(&out_path);

    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&out_path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .expect("ffmpeg rawvideo rgb24");
    assert!(raw.status.success());
    let frame_bytes = 96 * 64 * 3;
    assert!(raw.stdout.len() >= frame_bytes * 10);

    let mut blue_frames = 0usize;
    let mut blended_frames = 0usize;
    let mut red_frames = 0usize;
    let mut means = Vec::new();
    for frame in raw.stdout.chunks_exact(frame_bytes) {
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
    let probe = ffprobe_json(&main_out);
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
    assert_ffmpeg_decodes_cleanly(&proxy_path);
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
    #[cfg(target_os = "linux")]
    let xvfb = XvfbSession::start("1600x1000x24");
    for screen in ["settings", "studio", "capture"] {
        let png = snap_dir.join(format!("{screen}.png"));
        let mut snap_cmd = Command::new(&reloc_bin);
        #[cfg(target_os = "linux")]
        snap_cmd.env("DISPLAY", &xvfb.display);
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
    let probe_png = ffprobe_json(&studio_png);
    let png_w = probe_png["streams"][0]["width"].as_u64().unwrap() as usize;
    let png_h = probe_png["streams"][0]["height"].as_u64().unwrap() as usize;
    let raw_png = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&studio_png)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .unwrap();
    assert!(raw_png.status.success() && raw_png.stdout.len() == png_w * png_h * 3);
    // Sample Preview monitor center (~18% x, ~25% y) and Program monitor center (~53% x, ~25% y).
    let sample_rgb = |nx: f64, ny: f64| -> [u8; 3] {
        let px = ((png_w as f64 * nx) as usize).min(png_w - 1);
        let py = ((png_h as f64 * ny) as usize).min(png_h - 1);
        let off = (py * png_w + px) * 3;
        [raw_png.stdout[off], raw_png.stdout[off + 1], raw_png.stdout[off + 2]]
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

        let probe = ffprobe_json(&target);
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
        assert_ffmpeg_decodes_cleanly(&target);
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
fn software_av1_vp9_hevc_public_recording_and_roundtrip_source_decode_e2e() {
    use disc_library::media_pipeline::{
        av1::SoftwareAv1Decoder,
        av1_comparison_codec::Av1Decoder as ComparisonAv1Decoder,
        mkv::extract_mkv_video_any,
        vp9::Vp9Decoder,
    };

    // 1. Scoped malformed-codec failure must remain local and never take down the backend.
    {
        let work = Work::new("sw-enc-scoped-fail");
        let server = Server::start(&work);
        let bad = server.call_raw(
            "encode_profile",
            json!({"codec": "not-a-codec", "preference": "software"}),
        );
        assert_eq!(bad["isError"], true, "malformed codec must fail: {bad}");
        let status = server.call("studio_status", json!({}));
        assert!(status.is_object(), "backend must stay healthy after scoped failure");
    }

    // 2. Public served-RPC software AV1, VP9, and HEVC MKV recording + in-tree decode +
    //    public Matroska source roundtrip (re-feeding each recorded MKV into source_switch + capture).
    for (codec, rate_control, expected_mkv_id) in [
        ("av1", "vbr", "V_AV1"),
        ("vp9", "vbr", "V_VP9"),
        ("hevc", "cbr", "V_MPEGH/ISO/HEVC"),
    ] {
        let work = Work::new(&format!("sw-public-{codec}"));
        work.set_setting("capture.mode", "professional");
        work.set_setting("output.container", "mkv");
        work.set_setting("output.video_encoder", codec);
        work.set_setting("output.audio_encoder", "flac");
        work.set_setting("output.rate_control", rate_control);
        work.set_setting("output.video_bitrate_kbps", "600");
        work.set_setting("output.keyframe_interval_sec", "1");

        let media_src = work.media_fixture_with_sound("src", 115, 330.0, 550.0);
        let server = Server::start(&work);
        server.call(
            "encode_profile",
            json!({"codec": codec, "preference": "software"}),
        );
        server.call(
            "scene_new",
            json!({"name": "SwEncScene", "width": 96, "height": 64}),
        );
        server.call(
            "source_switch",
            json!({"kind": "media", "id": media_src, "scene": "SwEncScene"}),
        );
        server.call(
            "capture_start",
            json!({"name": format!("sw_{codec}"), "scene": "SwEncScene"}),
        );

        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 12 {
                break;
            }
            if st["capture"]["state"].as_str() == Some("finished") {
                let stop_diag = server.call_raw("capture_stop", json!({}));
                panic!(
                    "capture finished early in software {codec} MKV: status={st} stop={stop_diag}"
                );
            }
            assert!(
                Instant::now() < deadline,
                "timeout waiting for >= 12 frames in software {codec} MKV: {st}"
            );
            std::thread::sleep(Duration::from_millis(60));
        }

        let stopped = server.call("capture_stop", json!({}));
        let out_path = PathBuf::from(stopped["output"].as_str().unwrap());
        assert!(out_path.is_file(), "missing output for {codec}: {stopped}");
        let bytes = fs::read(&out_path).unwrap();
        assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3], "{codec} MKV missing EBML magic");
        assert!(
            bytes.windows(8).any(|w| w == b"matroska"),
            "{codec} MKV missing matroska doctype"
        );

        // Verify Matroska track header and decode every recorded video packet in-tree.
        let vtrack = extract_mkv_video_any(&out_path)
            .expect("extract recorded MKV video track")
            .expect("recorded MKV must carry a video track");
        assert_eq!(vtrack.codec_id, expected_mkv_id);
        assert_eq!((vtrack.width, vtrack.height), (96, 64));
        let packets: Vec<Vec<u8>> = vtrack.packets.iter().map(|p| p.data.clone()).collect();
        assert!(
            packets.len() >= 12,
            "recorded {codec} MKV must contain >= 12 video packets, got {}",
            packets.len()
        );

        match codec {
            "av1" => {
                // Verify both in-tree AV1 decoders read the recorded AV1 MKV stream cleanly.
                let mut primary_dec = if !vtrack.codec_private.is_empty() {
                    SoftwareAv1Decoder::from_av1c(&vtrack.codec_private)
                        .expect("open primary AV1 decoder from av1C")
                } else {
                    SoftwareAv1Decoder::from_sequence_obu(&packets[0])
                        .expect("open primary AV1 decoder from sequence OBU")
                };
                let mut cmp_dec = ComparisonAv1Decoder::new();
                if !vtrack.codec_private.is_empty() {
                    cmp_dec
                        .load_av1c(&vtrack.codec_private)
                        .expect("load av1C from recorded MKV");
                }
                let mut primary_frames = 0usize;
                let mut cmp_frames = 0usize;
                for pkt in &packets {
                    let dec = primary_dec
                        .decode_temporal_unit(pkt)
                        .expect("primary AV1 decoder must decode recorded packet");
                    for f in dec {
                        assert_eq!((f.width, f.height), (96, 64));
                        primary_frames += 1;
                    }
                    cmp_dec
                        .decode_temporal_unit(
                            pkt,
                            |_| Ok(()),
                            |f| {
                                assert_eq!((f.width, f.height), (96, 64));
                                cmp_frames += 1;
                                Ok(())
                            },
                        )
                        .expect("comparison AV1 decoder must decode recorded packet");
                }
                assert!(primary_frames >= 12, "AV1 primary decoded {primary_frames} frames");
                assert!(cmp_frames >= 12, "AV1 comparison decoded {cmp_frames} frames");
            }
            "vp9" => {
                let mut dec = Vp9Decoder::new();
                let mut keyframes = 0usize;
                let mut inter_frames = 0usize;
                for pkt in &packets {
                    let f = dec
                        .decode_packet(pkt)
                        .expect("VP9 decoder must decode recorded packet");
                    assert_eq!((f.width, f.height), (96, 64));
                    if f.keyframe {
                        keyframes += 1;
                    } else {
                        inter_frames += 1;
                    }
                }
                assert!(keyframes >= 1, "VP9 recording must contain at least one keyframe");
                assert!(
                    inter_frames >= 1,
                    "VP9 recording must use inter P-frames within the GOP (kf={keyframes}, inter={inter_frames})"
                );
            }
            "hevc" => {
                let mut keyframes = 0usize;
                let mut non_keyframes = 0usize;
                for pkt in &vtrack.packets {
                    let nal_type = (pkt.data[4] >> 1) & 0x3F;
                    if pkt.keyframe {
                        assert_eq!(nal_type, 19, "HEVC keyframe packet must carry IDR_W_RADL NAL");
                        keyframes += 1;
                    } else {
                        assert_eq!(nal_type, 1, "HEVC non-keyframe packet must carry TRAIL_R NAL");
                        non_keyframes += 1;
                    }
                }
                assert!(
                    vtrack.packets[0].keyframe,
                    "HEVC recording must start with an IDR keyframe"
                );
                assert!(keyframes >= 1, "HEVC recording must contain at least one IDR keyframe");
                assert!(
                    non_keyframes >= 1,
                    "HEVC recording must honor keyframe_interval_sec instead of emitting all-IDR (kf={keyframes}, non_kf={non_keyframes})"
                );
                let (_w, _h, frames) =
                    disc_library::media_pipeline::hevc::dec::decode_hvcc_samples_yuv420p(
                        &vtrack.codec_private,
                        &packets,
                    )
                    .expect("HEVC decoder must decode recorded MKV samples");
                assert!(frames.len() >= 12);
                assert_eq!((frames[0].width, frames[0].height), (96, 64));
            }
            _ => unreachable!(),
        }

        // 3. Public Matroska source roundtrip: feed the product's own recorded MKV
        //    back into source_switch + capture_start and verify it decodes cleanly.
        server.call(
            "source_switch",
            json!({"kind": "media", "id": out_path, "scene": "SwEncScene"}),
        );
        server.call(
            "capture_start",
            json!({"name": format!("roundtrip_{codec}"), "scene": "SwEncScene"}),
        );
        let rt_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let st = server.call("studio_status", json!({}));
            if st["capture"]["frames"].as_u64().unwrap_or(0) >= 6 {
                break;
            }
            assert!(
                Instant::now() < rt_deadline,
                "timeout decoding recorded {codec} MKV back through public source path: {st}"
            );
            std::thread::sleep(Duration::from_millis(60));
        }
        let rt_stopped = server.call("capture_stop", json!({}));
        let rt_out = PathBuf::from(rt_stopped["output"].as_str().unwrap());
        assert!(rt_out.is_file(), "roundtrip output missing for {codec}");
    }
}
