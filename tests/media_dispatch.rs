//! Binary and served entry points exercise real media dispatch, not only the engines.
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream, UdpSocket},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "disc-media-dispatch-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn drain_stderr(
    stderr: Option<std::process::ChildStderr>,
) -> Option<std::thread::JoinHandle<Vec<u8>>> {
    stderr.map(|mut pipe| {
        std::thread::spawn(move || {
            let mut drained = Vec::new();
            let _ = pipe.read_to_end(&mut drained);
            drained
        })
    })
}

fn process(s: &Scratch) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", &s.0);
    cmd
}
fn cli(s: &Scratch, name: &str, request: Value) -> Value {
    let flag = format!("--{}", name.replace('_', "-"));
    let output = process(s)
        .args([&flag, &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{name} {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn clip(s: &Scratch) -> PathBuf {
    let path = s.path("source.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 3,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    fs::write(&path, bytes).unwrap();
    path
}
fn free_udp_port() -> u16 {
    UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
struct Rpc {
    _server: Server,
    addr: String,
    key: String,
}
impl Rpc {
    fn start(s: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(s)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(s.path("harness-v2.key")).unwrap();
        Self {
            _server: server,
            addr,
            key,
        }
    }
    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}", self.addr, self.key.trim(), body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let envelope: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name":name,"arguments":{"input":input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }
    fn listed(&self, name: &str) {
        let result = self.call("tools/list", json!({}));
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name}: {result}"
        );
    }
}

fn sample_count(bytes: &[u8]) -> u32 {
    fn scan(bytes: &[u8]) -> u32 {
        let mut offset = 0;
        let mut samples = 0;
        while offset + 8 <= bytes.len() {
            let size = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            if size < 8 || offset + size > bytes.len() {
                break;
            }
            let kind = &bytes[offset + 4..offset + 8];
            let payload = &bytes[offset + 8..offset + size];
            if kind == b"stsz" && payload.len() >= 12 {
                samples += u32::from_be_bytes(payload[8..12].try_into().unwrap());
            }
            if matches!(kind, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
                samples += scan(payload);
            }
            offset += size;
        }
        samples
    }
    scan(bytes)
}
fn assert_media(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 100, "{} is empty", path.display());
    assert!(
        bytes.windows(4).any(|w| w == b"ftyp"),
        "{} is not an MP4",
        path.display()
    );
    assert!(
        bytes.windows(4).any(|w| w == b"mdat"),
        "{} has no media samples",
        path.display()
    );
    assert!(
        sample_count(&bytes) > 0,
        "{} has no indexed video frames",
        path.display()
    );
}

#[test]
fn render_worker_settings_follow_explicit_environment_and_saved_precedence() {
    let s = Scratch::new();
    let source = clip(&s);
    let set = process(&s)
        .args(["--settings-set", "render.workers=2"])
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let saved = cli(
        &s,
        "render_queue",
        json!({"action":"render","source":source,"output":s.path("saved.mp4")}),
    );
    assert_eq!(saved["workers"], 2, "{saved}");
    let input = json!({"action":"render","source":source,"output":s.path("environment.mp4")});
    let env = process(&s)
        .env("DISC_LIBRARY_RENDER_WORKERS", "3")
        .args(["--render-queue", &input.to_string()])
        .output()
        .unwrap();
    assert!(
        env.status.success(),
        "{}",
        String::from_utf8_lossy(&env.stderr)
    );
    let environment: Value = serde_json::from_slice(&env.stdout).unwrap();
    assert_eq!(environment["workers"], 3, "{environment}");
    let request = json!({"source":source,"output":s.path("explicit.mp4"),"workers":1});
    let output = process(&s)
        .env("DISC_LIBRARY_RENDER_WORKERS", "3")
        .args(["--render-queue", "render", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let explicit: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(explicit["workers"], 1, "{explicit}");
}

#[test]
fn render_queue_cli_and_rpc_write_media_and_track_jobs() {
    let s = Scratch::new();
    let source = clip(&s);
    let output = s.path("render.mp4");
    let request = json!({"action":"submit","source":source,"output":output,"workers":2,"bitrate_kbps":600,"height":0});
    let submitted = cli(&s, "render_queue", request);
    let id = submitted["id"].clone();
    assert!(!id.is_null(), "{submitted}");
    let status = cli(&s, "render_queue", json!({"action":"status","id":id}));
    assert_eq!(status["id"], id);
    let run = cli(&s, "render_queue", json!({"action":"run","workers":2}));
    assert!(
        run["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|j| j["id"] == id && j["state"] == "completed"),
        "{run}"
    );
    assert_media(&output);
    let rpc = Rpc::start(&s);
    rpc.listed("render_queue");
    let served = rpc.tool("render_queue", json!({"action":"status","id":id}));
    assert_eq!(served["state"], "completed", "{served}");
    let direct = rpc.call("render_queue", json!({"action":"status","id":id}));
    assert_eq!(direct["state"], "completed", "{direct}");
    let cancel_output = s.path("cancel.mp4");
    let pending = rpc.tool(
        "render_queue",
        json!({"action":"submit","source":source,"output":cancel_output}),
    );
    let cancelled = rpc.tool(
        "render_queue",
        json!({"action":"cancel","id":pending["id"]}),
    );
    assert_eq!(cancelled["state"], "cancelled", "{cancelled}");
    let drained = rpc.tool("render_queue", json!({"action":"run","workers":2}));
    assert!(drained["jobs"].as_array().unwrap().is_empty(), "{drained}");
    let status = rpc.tool(
        "render_queue",
        json!({"action":"status","id":pending["id"]}),
    );
    assert_eq!(status["state"], "cancelled", "{status}");
    assert!(!cancel_output.exists());
    let rpc_output = s.path("served-render.mp4");
    let rendered = rpc.tool("render_queue", json!({"action":"render","source":source,"output":rpc_output,"workers":2,"bitrate_kbps":600,"height":0}));
    assert_eq!(rendered["state"], "completed", "{rendered}");
    assert!(rendered["frames"].as_u64().unwrap_or(0) > 0, "{rendered}");
    assert_media(&rpc_output);
}

#[test]
fn srt_cli_and_rpc_transfer_real_clip() {
    let s = Scratch::new();
    let set = process(&s)
        .args(["--settings-set", "srt.timeout_ms=6000"])
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let source = clip(&s);
    let output = s.path("received.m2v");
    let port = free_udp_port();
    let bind = format!("127.0.0.1:{port}");
    let listen =
        json!({"action":"listen","role":"listener","output":output,"bind":bind,"timeout_ms":15000});
    let mut receiver = process(&s)
        .args(["--transport-srt", &listen.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    std::thread::sleep(Duration::from_millis(150));
    let send =
        json!({"action":"send","role":"caller","source":source,"bind":"127.0.0.1:0","peer":bind});
    let sent = cli(&s, "transport_srt", send);
    assert_eq!(sent["timeout_ms"], 6000, "{sent}");
    let received = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        received.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    let receipt: Value = serde_json::from_slice(&received.stdout).unwrap();
    assert!(sent["packet_count"].as_u64().unwrap_or(0) > 0, "{sent}");
    assert!(
        receipt["packet_count"].as_u64().unwrap_or(0) > 0,
        "{receipt}"
    );
    assert_eq!(fs::read(&source).unwrap(), fs::read(&output).unwrap());
    let rpc = Rpc::start(&s);
    rpc.listed("transport_srt");
    let second = s.path("received-rpc.m2v");
    let port = free_udp_port();
    let bind = format!("127.0.0.1:{port}");
    let listen =
        json!({"action":"listen","role":"listener","output":second,"bind":bind,"timeout_ms":15000});
    let mut receiver = process(&s)
        .args(["--transport-srt", &listen.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    std::thread::sleep(Duration::from_millis(150));
    let sent = rpc.tool("transport_srt", json!({"action":"send","role":"caller","source":source,"bind":"127.0.0.1:0","peer":bind,"timeout_ms":15000}));
    assert_eq!(sent["timeout_ms"], 15000, "{sent}");
    let received = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        received.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    assert!(sent["packet_count"].as_u64().unwrap_or(0) > 0);
    assert_eq!(fs::read(&source).unwrap(), fs::read(&second).unwrap());
    let third = s.path("received-direct.m2v");
    let bind = format!("127.0.0.1:{}", free_udp_port());
    let listen =
        json!({"action":"listen","role":"listener","output":third,"bind":bind,"timeout_ms":15000});
    let mut receiver = process(&s)
        .args(["--transport-srt", &listen.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    std::thread::sleep(Duration::from_millis(150));
    let direct = rpc.call("transport_srt", json!({"action":"send","role":"caller","source":source,"bind":"127.0.0.1:0","peer":bind,"timeout_ms":15000}));
    let received = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        received.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    assert!(direct["packet_count"].as_u64().unwrap_or(0) > 0, "{direct}");
    assert_eq!(fs::read(&source).unwrap(), fs::read(&third).unwrap());
    for received in [output, second, third] {
        assert_eq!(
            mpeg2::decode_mpeg2(&fs::read(received).unwrap())
                .unwrap()
                .len(),
            3
        );
    }
}

#[test]
fn rendezvous_from_command_sender_to_served_receiver() {
    let s = Scratch::new();
    let rpc = Rpc::start(&s);
    let source = clip(&s);
    let received = s.path("meeting.m2v");
    let (sender, receiver) = {
        let first = UdpSocket::bind("127.0.0.1:0").unwrap();
        let second = UdpSocket::bind("127.0.0.1:0").unwrap();
        (
            first.local_addr().unwrap().to_string(),
            second.local_addr().unwrap().to_string(),
        )
    };
    let input = json!({"source":source,"role":"rendezvous","bind":sender,"peer":receiver,"timeout_ms":8000});
    let mut command = process(&s)
        .args(["--transport-srt", "send", &input.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let command_stderr = drain_stderr(command.stderr.take());
    let report=rpc.tool("transport_srt",json!({"action":"receive","role":"rendezvous","output":received,"bind":receiver,"peer":sender,"timeout_ms":8000}));
    let sent = command.wait_with_output().unwrap();
    let command_err = command_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        sent.status.success(),
        "{}",
        String::from_utf8_lossy(&command_err)
    );
    let receipt: Value = serde_json::from_slice(&sent.stdout).unwrap();
    assert!(report["packet_count"].as_u64().unwrap() > 0);
    assert_eq!(report["packet_count"], receipt["packet_count"]);
    let bytes = fs::read(received).unwrap();
    assert_eq!(bytes, fs::read(source).unwrap());
    assert_eq!(mpeg2::decode_mpeg2(&bytes).unwrap().len(), 3);
}

#[test]
fn pipeline_applies_saved_filters_and_isolates_invalid_presets() {
    let s = Scratch::new();
    let source = clip(&s);
    let settings =
        json!({"overrides":{"upscale.denoise":true,"video_filters":"{broken","render.workers":2}});
    fs::write(s.path("studio.json"), settings.to_string()).unwrap();
    let invalid = process(&s)
        .args(["--video-filters", "{}"])
        .output()
        .unwrap();
    let reason = String::from_utf8_lossy(&invalid.stderr);
    assert!(
        !invalid.status.success()
            && reason.contains("studio.json")
            && reason.contains("video_filters"),
        "{reason}"
    );
    let valid = process(&s)
        .args(["--settings-get", "render.workers"])
        .output()
        .unwrap();
    assert!(valid.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&valid.stdout).unwrap()["value"],
        2
    );
    for (name, explicit) in [("clean.mp4", false), ("plain.mp4", true)] {
        let output = s.path(name);
        let mut cmd = process(&s);
        cmd.arg("--pipeline").arg(&source).arg(&output).arg("--cpu");
        if explicit {
            cmd.arg("--no-denoise");
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["pictures"], 3);
        assert_eq!(report["container_tracks"], 1);
        assert_eq!(
            report["engine"]
                .as_str()
                .unwrap()
                .contains("noise reduction on"),
            !explicit
        );
        assert_media(&output);
    }
    let repair = process(&s)
        .args(["--settings-set", "video_filters={}"])
        .output()
        .unwrap();
    assert!(
        repair.status.success(),
        "{}",
        String::from_utf8_lossy(&repair.stderr)
    );
}

#[test]
fn disc_command_reads_the_feature_angle_map() {
    let s = Scratch::new();
    let output = process(&s)
        .args(["--dvd-nav", "tests/fixtures/book_of_life"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let titles: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(titles["titles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["title_set"] == 2
            && t["angles"] == 3
            && t["cells"] == 70
            && t["chapters"] == 29));
}
