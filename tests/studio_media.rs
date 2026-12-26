//! File-backed Studio operations through the installed binary and served bridge.
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use base64::Engine as _;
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

struct Work(PathBuf);
static WORK_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
impl Work {
    fn new() -> Self {
        let seq = WORK_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("studio-media-{}-{seq}-{stamp}", std::process::id()));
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
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.0);
        command
    }
    fn video(&self) -> PathBuf {
        let path = self.file("source.m2v");
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 4,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        });
        assert!(bytes.len() > 100);
        fs::write(&path, bytes).unwrap();
        path
    }
    fn cli(&self, name: &str, input: Value) -> Value {
        let flag = format!("--{}", name.replace('_', "-"));
        let output = self
            .command()
            .args([&flag, &input.to_string()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
}

#[test]
fn pipeline_filters_real_video_and_writes_readable_movie() {
    let work = Work::new();
    let source = work.video();
    let output = work.file("pipeline.mp4");
    let steps = json!([{"operation":"video_filters","amount":1.7,"radius":1,"threshold":0.0}]);
    let result = work
        .command()
        .arg("--pipeline")
        .arg(&source)
        .arg(&output)
        .arg("archival-master")
        .arg("--steps")
        .arg(steps.to_string())
        .arg("--cpu")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let receipt: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(receipt["output"], json!(output));
    assert!(receipt["pictures"].as_u64().unwrap_or(0) > 0, "{receipt}");
    let bytes = movie(&output);
    assert!(sample_count(&bytes) >= receipt["pictures"].as_u64().unwrap());
    let inspected = work.file("pipeline-inspected.mp4");
    let readback = work.cli(
        "interchange_atoms",
        json!({"source":output,"output":inspected,"horizontal":4,"vertical":3}),
    );
    assert_eq!(readback["output"], json!(inspected));
    assert!(movie(&inspected).windows(4).any(|w| w == b"pasp"));
}

#[test]
fn watch_video_profiles_inherit_and_override_delivery_settings() {
    let work = Work::new();
    let folder = work.file("incoming");
    fs::create_dir(&folder).unwrap();
    fs::copy(work.video(), folder.join("scene.m2v")).unwrap();
    let server = Server::start(&work);
    let scan = server.tool("render_queue", json!({
        "action":"watch","directory":folder,"settle_ms":1,"height":16,"bitrate_kbps":900,
        "steps":[{"operation":"video_filters","effect":"sharpen","amount":1.5}],
        "presets":[
            {"name":"video","output_suffix":".review.mp4"},
            {"name":"video","output_suffix":".master.mp4","settings":{"height":"32","bitrate_kbps":"1800"}}
        ]
    }));
    assert_eq!(scan["ids"].as_array().unwrap().len(), 2, "{scan}");
    let result = work.cli("render_queue", json!({"action":"run","max_attempts":1}));
    assert_eq!(result["jobs"].as_array().unwrap().len(), 2, "{result}");
    for (name, height) in [("review", 16), ("master", 32)] {
        let path = folder.join(format!("scene.{name}.mp4"));
        movie(&path);
        let read = work.cli(
            "video_filters",
            json!({
                "source":path,"output":work.file(&format!("{name}.mp4"))
            }),
        );
        assert_eq!(read["height"], height);
        assert!(read["frames"].as_u64().unwrap() > 0);
    }
}

#[test]
fn served_watch_keeps_scanning_until_stopped() {
    let work = Work::new();
    let folder = work.file("live-incoming");
    fs::create_dir(&folder).unwrap();
    let server = Server::start(&work);
    let started = server.tool(
        "render_queue",
        json!({
            "action":"watch_start","directory":folder,"settle_ms":20,"poll_ms":20,
            "workers":2,"max_attempts":1,
            "presets":[{"name":"video","output_suffix":".review.mp4"},
                {"name":"video","output_suffix":".master.mp4"}]
        }),
    );
    assert_eq!(started["enabled"], true, "{started}");
    fs::copy(work.video(), folder.join("scene.m2v")).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let mut finished = false;
    let expected_folder = fs::canonicalize(&folder).unwrap_or_else(|_| folder.clone());
    while std::time::Instant::now() < deadline {
        let status = server.tool("render_queue", json!({"action":"watch_status"}));
        let reported_dir = PathBuf::from(status["directory"].as_str().unwrap_or_default());
        assert_eq!(
            fs::canonicalize(&reported_dir).unwrap_or(reported_dir),
            expected_folder,
            "{status}"
        );
        if status["queue"]["completed"].as_u64().unwrap_or(0) == 2 {
            finished = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let stopped = server.tool("render_queue", json!({"action":"watch_stop"}));
    assert_eq!(stopped["enabled"], false);
    assert!(finished, "served watch did not finish both presets");
    movie(&folder.join("scene.review.mp4"));
    movie(&folder.join("scene.master.mp4"));
}

#[test]
fn encrypted_live_packet_crosses_cli_and_served_transport() {
    let work = Work::new();
    let encoded = fs::read(work.video()).unwrap();
    assert!(encoded.starts_with(&[0, 0, 1]), "fixture is not MPEG video");
    let bind = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = bind.local_addr().unwrap().to_string();
    drop(bind);
    let passphrase = "studio transport fixture phrase";
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let receiver = scope.spawn(|| {
            let server = Server::start(&work);
            ready_tx.send(()).unwrap();
            server.tool("transport_srt", json!({"action":"live-receive","role":"listener","bind":address,"passphrase":passphrase,"count":1,"timeout_ms":8000}))
        });
        ready_rx.recv().unwrap();
        let wait_start = std::time::Instant::now();
        while UdpSocket::bind(&address).is_ok() {
            assert!(
                wait_start.elapsed() < Duration::from_secs(10),
                "SRT live-receive listener did not bind {address}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let sent = work.cli("transport_srt", json!({"action":"live-send","role":"caller","bind":"127.0.0.1:0","peer":address,"passphrase":passphrase,"timeout_ms":8000,"packets":[{"kind":1,"pts_ms":40,"payload_base64":base64::engine::general_purpose::STANDARD.encode(&encoded)}]}));
        assert_eq!(sent["packets"], 1, "{sent}");
        let received = receiver.join().unwrap();
        let packet = &received["packets"][0];
        assert_eq!(packet["kind"], 1);
        assert_eq!(packet["pts_ms"], 40);
        let payload = base64::engine::general_purpose::STANDARD
            .decode(packet["payload_base64"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            payload, encoded,
            "encrypted transport changed the encoded frame packet"
        );
    });
}

struct Server {
    child: Child,
    addr: String,
    key: String,
}
impl Server {
    fn start(work: &Work) -> Self {
        Self::configured(work, &[])
    }
    fn configured(work: &Work, environment: &[(&str, &str)]) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .command()
            .envs(environment.iter().copied())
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
    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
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
        self.call(name, json!({"input":input.to_string()}))
    }
    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name":name,"arguments":arguments}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }
}

#[test]
fn scene_listener_records_the_live_program_with_sound() {
    let incoming = Work::new();
    let outgoing = Work::new();
    let video = outgoing.video();
    let sound = outgoing.file("sound.wav");
    wave(&sound, 3);
    let program = outgoing.file("program.mp4");
    outgoing.cli(
        "studio_audio_mixer",
        json!({
            "source":video,"output":program,"media":true,
            "tracks":[{"source":video},{"source":sound}]
        }),
    );
    let addr = UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let phrase = ("DISC_LIBRARY_SRT_PASSPHRASE", "program return path");
    let receiver = Server::configured(&incoming, &[phrase]);
    let sender = Server::configured(
        &outgoing,
        &[
            phrase,
            ("DISC_CAPTURE_STREAM", &format!("srt://{addr}?mode=caller")),
        ],
    );
    for server in [&receiver, &sender] {
        server.call(
            "scene_new",
            json!({"name":"Program","width":64,"height":32}),
        );
    }
    receiver.call(
        "source_switch",
        json!({"kind":"srt","id":format!("srt://{addr}")}),
    );
    sender.call("source_switch", json!({"kind":"media","id":program}));
    let mixer = sender.call("studio_status", json!({}));
    assert_eq!(
        mixer["source_tracks"][0],
        json!({"track":2,"source":program})
    );
    sender.call("audio_gain", json!({"track":2,"gain_db":-3.0}));
    receiver.call("capture_start", json!({"name":"incoming"}));
    let started = std::time::Instant::now();
    while UdpSocket::bind(addr).is_ok() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "listener did not bind"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    sender.call("capture_start", json!({"name":"outgoing"}));
    let last_receiver;
    let last_sender;
    let started = std::time::Instant::now();
    loop {
        let status = receiver.call("studio_status", json!({}));
        let replay_packets = status["replay"]["packet_count"].as_u64().unwrap_or(0);
        let receiver_frames = status["capture"]["frames"].as_u64().unwrap_or(0);
        let sender_status = sender.call("studio_status", json!({}));
        let sender_frames = sender_status["capture"]["frames"].as_u64().unwrap_or(0);
        let receiver_has_audio = status["audio_tracks"]
            .as_array()
            .is_some_and(|tracks| tracks.iter().any(|t| t["peak"].as_f64().unwrap_or(0.0) > 0.0));
        if replay_packets > 45 && receiver_frames >= 45 && sender_frames >= 45 && receiver_has_audio {
            last_receiver = status;
            last_sender = sender_status;
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(40),
            "receiver={status}\nsender={sender_status}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    sender.call("capture_stop", json!({}));
    receiver.call("capture_stop", json!({}));
    let clip = receiver.call("replay_save", json!({"duration_seconds":5,"name":"return"}));
    assert!(clip["audio_packet_count"].as_u64().unwrap() > 0, "{clip}");
    assert!(clip["video_packet_count"].as_u64().unwrap() > 0, "{clip}");
    let decoded = incoming.cli(
        "video_filters",
        json!({
            "source":clip["saved"],"output":incoming.file("readback.mp4")
        }),
    );
    assert_eq!(decoded["frames"], clip["video_packet_count"]);
    assert_eq!(decoded["audio_preserved"], true);
    let returned = incoming.file("returned.wav");
    incoming.cli(
        "render_queue",
        json!({
            "action":"render","source":clip["saved"],"output":returned,"max_attempts":1
        }),
    );
    let (sample_bytes, nonzero) = wave_samples(&returned);
    assert!(
        nonzero,
        "The returned track is silent (sample_bytes={sample_bytes}, clip={clip}, receiver={last_receiver}, sender={last_sender})"
    );
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn box_count(bytes: &[u8], kind: &[u8; 4]) -> usize {
    fn scan(bytes: &[u8], kind: &[u8; 4]) -> usize {
        let mut pos = 0;
        let mut count = 0;
        while pos + 8 <= bytes.len() {
            let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            if size < 8 || pos + size > bytes.len() {
                break;
            }
            let tag = &bytes[pos + 4..pos + 8];
            if tag == kind {
                count += 1;
            }
            if matches!(tag, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
                count += scan(&bytes[pos + 8..pos + size], kind);
            }
            pos += size;
        }
        count
    }
    scan(bytes, kind)
}
fn movie(path: &Path) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 100, "{} is empty", path.display());
    for kind in [b"ftyp", b"moov", b"mdat", b"stsz"] {
        assert!(
            box_count(&bytes, kind) > 0,
            "{} lacks {:?}",
            path.display(),
            kind
        );
    }
    assert!(
        sample_count(&bytes) > 0,
        "{} has no indexed media packets",
        path.display()
    );
    assert!(
        bytes.windows(4).any(|w| w == b"avc1"),
        "{} has no video stream",
        path.display()
    );
    bytes
}
fn sample_count(bytes: &[u8]) -> u64 {
    let mut pos = 0;
    let mut count = 0;
    while pos + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > bytes.len() {
            break;
        }
        let tag = &bytes[pos + 4..pos + 8];
        if tag == b"stsz" && size >= 20 {
            count += u64::from(u32::from_be_bytes(
                bytes[pos + 16..pos + 20].try_into().unwrap(),
            ));
        }
        if matches!(tag, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
            count += sample_count(&bytes[pos + 8..pos + size]);
        }
        pos += size;
    }
    count
}

#[test]
fn video_operations_write_playable_samples_from_cli_and_rpc() {
    let work = Work::new();
    let source = work.video();
    let base = work.file("base.mp4");
    work.cli(
        "render_queue",
        json!({"action":"render","source":source,"output":base,"height":0,"bitrate_kbps":600}),
    );
    movie(&base);
    let server = Server::start(&work);
    let filtered = work.file("filtered.mp4");
    let filter_result = work.cli(
        "video_filters",
        json!({"source":base,"output":filtered,"amount":1.5,"radius":1}),
    );
    assert_eq!(filter_result["output"], json!(filtered));
    assert_ne!(
        movie(&filtered),
        movie(&base),
        "filter left every media packet unchanged"
    );
    let rotated = work.file("rotated.mp4");
    let rotation = server.tool(
        "keyframe_motion",
        json!({"source":base,"output":rotated,"degrees":12,"end_degrees":-12}),
    );
    assert_eq!(rotation["output"], json!(rotated));
    assert_ne!(
        movie(&rotated),
        movie(&base),
        "motion left every media packet unchanged"
    );
    let aspect = work.file("aspect.mp4");
    let ratio = server.tool(
        "interchange_atoms",
        json!({"source":base,"output":aspect,"horizontal":4,"vertical":3}),
    );
    assert_eq!(ratio["output"], json!(aspect));
    let bytes = movie(&aspect);
    assert!(bytes.windows(4).any(|w| w == b"pasp"));
    assert_ne!(bytes, movie(&base));
}

fn wave(path: &Path, phase: usize) {
    let rate = 48_000u32;
    let frames = 8192usize;
    let mut bytes = Vec::with_capacity(44 + frames * 4);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
    for index in 0..frames {
        let value = (((index + phase) % 97) as i16 - 48) * 400;
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&(-value).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}
fn wave_samples(path: &Path) -> (usize, bool) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut at = 12;
    let mut sample_size = 0;
    let mut nonzero = false;
    while at + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = at + 8;
        assert!(body + len <= bytes.len());
        if &bytes[at..at + 4] == b"data" {
            sample_size = len;
            nonzero = bytes[body..body + len].iter().any(|b| *b != 0);
        }
        at = body + len + (len % 2);
    }
    assert!(sample_size > 0, "{} has no audio packets", path.display());
    (sample_size, nonzero)
}

#[test]
fn audio_operations_write_real_samples_via_cli_and_rpc() {
    let work = Work::new();
    let source = work.file("source.wav");
    let second = work.file("second.wav");
    wave(&source, 0);
    wave(&second, 7);
    let server = Server::start(&work);
    let cases = [
        ("studio_audio_mixer", json!({"gain_db":-6})),
        ("mixer_widgets", json!({"gain_db":-3})),
        ("audio_restoration", json!({})),
        (
            "scene_transitions",
            json!({"second":second,"duration_seconds":0.1,"shape":"equal_power"}),
        ),
        ("time_remap", json!({"speed":1.5})),
        (
            "multicam_sync",
            json!({"second":second,"max_lag":24,"window":512,"min_overlap":128}),
        ),
    ];
    for (index, (name, options)) in cases.into_iter().enumerate() {
        let output = work.file(&format!("{name}.wav"));
        let mut request = options.as_object().unwrap().clone();
        request.insert("source".into(), json!(source));
        request.insert("output".into(), json!(output));
        let receipt = if index % 2 == 0 {
            work.cli(name, Value::Object(request))
        } else {
            server.tool(name, Value::Object(request))
        };
        assert_eq!(receipt["output"], json!(output), "{name}: {receipt}");
        let (length, nonzero) = wave_samples(&output);
        assert!(length >= 512, "{name} emitted too little audio");
        assert!(nonzero, "{name} emitted silent audio");
        if name != "audio_restoration" {
            assert_ne!(
                fs::read(&output).unwrap(),
                fs::read(&source).unwrap(),
                "{name} only copied the source"
            );
        }
    }
}

#[test]
fn edit_operations_transform_media_packets() {
    let work = Work::new();
    let source = work.video();
    let base = work.file("edit-source.mp4");
    work.cli(
        "render_queue",
        json!({"action":"render","source":source,"output":base,"height":0,"bitrate_kbps":600}),
    );
    let initial = movie(&base);
    let server = Server::start(&work);
    let proxy = work.file("proxy.mp4");
    let receipt = work.cli(
        "proxy_smartrender",
        json!({"source":base,"output":proxy,"mode":"proxy","width":32,"height":16}),
    );
    assert_eq!(receipt["output"], json!(proxy));
    let reduced = movie(&proxy);
    assert_ne!(reduced, initial);
    let revised = work.file("revised.mp4");
    let report = server.tool(
        "capture_playbooks",
        json!({"source":base,"output":revised,"text":"# Reverse\n```action\nreverse\n```\n"}),
    );
    assert_eq!(report["output"], json!(revised));
    assert_ne!(movie(&revised), initial);
    let cut = work.file("cut.mp4");
    let decision = "TITLE: Short Cut\nFCM: NON-DROP FRAME\n001  REEL01   V     C      01:00:00:00 01:00:00:02 00:00:00:00 00:00:00:02\n* FROM CLIP NAME: Source\n";
    let edit = server.tool(
        "timeline_edl",
        json!({"source":base,"output":cut,"text":decision,"fps":25,"denominator":1}),
    );
    assert_eq!(edit["output"], json!(cut));
    assert_ne!(movie(&cut), initial);
    let wave_source = work.file("edit-audio.wav");
    wave(&wave_source, 3);
    let tagged = work.file("tagged.wav");
    let tags = work.cli(
        "media_organizer",
        json!({"source":wave_source,"output":tagged}),
    );
    assert_eq!(tags["output"], json!(tagged));
    assert!(wave_samples(&tagged).1);
    assert!(fs::read(&tagged).unwrap().windows(4).any(|w| w == b"LIST"));
}

#[test]
fn mixed_movie_keeps_video_and_audio_through_a_render_chain() {
    let work = Work::new();
    let source = work.video();
    assert!(fs::metadata(&source).unwrap().len() > 100);
    let sound = work.file("sound.wav");
    wave(&sound, 4);
    let server = Server::start(&work);
    let mixed = work.file("mixed.mp4");
    let mix = server.tool(
        "studio_audio_mixer",
        json!({"source":source,"output":mixed,"media":true,"tracks":[{"source":source},{"source":sound,"gain_db":-6.0}]}),
    );
    assert_eq!(mix["output"], json!(mixed));
    let mixed_bytes = movie(&mixed);
    assert!(
        mixed_bytes.windows(4).any(|w| w == b"soun"),
        "mixer lost the audio track"
    );
    assert!(
        mixed_bytes.windows(4).any(|w| w == b"mp4a"),
        "mixer emitted no playable audio packets"
    );
    let filtered = work.file("mixed-filtered.mp4");
    let filter = work.cli(
        "video_filters",
        json!({"source":mixed,"output":filtered,"amount":1.6,"radius":1}),
    );
    assert_eq!(filter["output"], json!(filtered));
    let filtered_bytes = movie(&filtered);
    assert!(
        filtered_bytes.windows(4).any(|w| w == b"soun"),
        "filter lost the audio track"
    );
    assert_ne!(
        filtered_bytes, mixed_bytes,
        "the filter did not change the movie"
    );
    let rendered = work.file("mixed-rendered.mp4");
    let render = server.tool("render_queue", json!({"action":"render","source":filtered,"output":rendered,"height":0,"bitrate_kbps":600,"max_attempts":1}));
    assert_eq!(render["output"], json!(rendered));
    let rendered_bytes = movie(&rendered);
    assert!(
        rendered_bytes.windows(4).any(|w| w == b"soun"),
        "render lost the audio track"
    );
}

#[test]
fn proxy_copy_title_and_aperture_survive_public_readback() {
    let work = Work::new();
    let input = work.video();
    let proxy = work.file("review.mp4");
    work.cli(
        "proxy_smartrender",
        json!({"source":input,"output":proxy,"mode":"proxy","width":32,"height":16}),
    );
    let copy = work.file("excerpt.mp4");
    let copied = work.cli(
        "proxy_smartrender",
        json!({"source":proxy,"output":copy,"mode":"render","spans":[{"start":0,"end":3}]}),
    );
    assert_eq!(copied["copied_frames"], 3);
    movie(&copy);
    let server = Server::start(&work);
    let title = work.file("title.mp4");
    let marked = server.tool(
        "motion_graphics",
        json!({"source":copy,"output":title,"title":"CUT","font_size":7,
        "title_x":1,"title_y":1,"start_frame":1,"end_frame":3}),
    );
    assert_eq!(marked["frames"], 3);
    assert_ne!(movie(&copy), movie(&title));
    let tagged = work.file("aperture.mp4");
    server.tool(
        "interchange_atoms",
        json!({"source":title,"output":tagged,"horizontal":4,"vertical":3,
        "crop_width_n":28,"crop_height_n":14,"horizontal_offset_n":-1}),
    );
    let bytes = movie(&tagged);
    for name in [b"pasp", b"clap"] {
        assert!(bytes.windows(4).any(|w| w == name));
    }
    let destination = work.file("library");
    fs::create_dir(&destination).unwrap();
    let organized = server.tool(
        "media_organizer",
        json!({"source":tagged,"output":destination,"title":"Excerpt"}),
    );
    let written = destination.join("Excerpt.mp4");
    assert_eq!(organized["output"], json!(written));
    assert!(movie(&written).windows(7).any(|w| w == b"Excerpt"));
    let catalog: Value =
        serde_json::from_slice(&fs::read(work.file("recordings.json")).unwrap()).unwrap();
    assert_eq!(catalog["entries"][0]["file_name"], "Excerpt.mp4");
    assert!(!catalog.to_string().contains("disc-media-catalog"));
}

#[test]
fn the_audio_mixer_presets_and_desk_options_reach_the_cli_and_mcp() {
    let work = Work::new();
    let source = work.file("voice.wav");
    let music = work.file("music.wav");
    wave(&source, 0);
    wave(&music, 1);
    let output = work.file("voice-mixed.wav");
    let monitor_out = work.file("voice-monitor.wav");
    let request = json!({
        "tracks": [
            {
                "source": source,
                "name": "Dialogue",
                "preset": "voice_dialogue",
                "de_esser_enabled": true,
                "routes": [{"bus": 0, "level_db": 0.0, "tap": "post_fader"}, {"bus": 1, "level_db": 0.0, "tap": "pre_fader"}]
            },
            {
                "source": music,
                "name": "MusicBed",
                "eq": {
                    "high_pass_hz": 40.0,
                    "high_pass_slope": 24,
                    "bands": [{"kind": "tilt_shelf", "frequency_hz": 1200.0, "gain_db": 2.0, "q": 0.707}]
                },
                "compressor": {
                    "threshold_db": -18.0,
                    "ratio": 3.0,
                    "rms_ms": 10.0,
                    "mix": 0.8,
                    "sidechain": {
                        "source_track": 0,
                        "threshold_db": -26.0,
                        "ratio": 4.0,
                        "depth_db": 10.0,
                        "key_hpf_hz": 100.0
                    }
                },
                "routes": "0:-3.0:post_fader"
            }
        ],
        "output": output,
        "monitor_output": monitor_out,
        "buses": [
            {
                "name": "Program",
                "destination": "output",
                "channels": 2,
                "gain_db": 0.0,
                "compressor": {"threshold_db": -14.0, "ratio": 2.0},
                "limiter": {"ceiling_db": -1.0, "lookahead_ms": 5.0}
            },
            {
                "name": "Cue",
                "destination": "monitor",
                "channels": 2,
                "gain_db": 0.0
            }
        ],
        "resource_mode": "yolo"
    });
    let result = work.cli("studio_audio_mixer", request.clone());
    assert_eq!(result["output"], json!(output));
    assert!(monitor_out.is_file(), "monitor_output WAV must be written");
    let detail = &result["detail"];
    assert_eq!(detail["policy"]["resource_mode"], "yolo");
    assert_eq!(detail["policy"]["software_caps_lifted"], true);
    assert_eq!(detail["policy"]["accelerators_uncapped"], true);
    assert!(detail["policy"]["cores"].as_u64().unwrap() >= 1);
    assert_eq!(detail["bus_levels"][0]["name"], "Program");
    assert_eq!(detail["bus_levels"][1]["name"], "Cue");
    assert!(detail["bus_levels"][0]["rms_db"].as_f64().unwrap().is_finite());
    assert_eq!(detail["track_reductions"][0]["name"], "Dialogue");
    assert_eq!(detail["track_reductions"][1]["name"], "MusicBed");
    assert!(detail["track_reductions"][0]["de_esser_reduction_db"].is_number());
    assert!(detail["track_reductions"][1]["sidechain_reduction_db"].is_number());
    assert!(detail["true_peak"].as_f64().unwrap().is_finite());
    assert!(detail["true_peak_db"].as_f64().unwrap().is_finite());
    assert!(detail["rms_db"].as_f64().unwrap().is_finite());
    assert!(detail["output_loudness"].is_object());

    let presets = work.cli("mixer_presets", json!({}));
    let names: Vec<&str> = presets["presets"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|preset| preset["name"].as_str())
        .collect();
    assert_eq!(
        names,
        [
            "voice_dialogue",
            "music_master",
            "program_loudness",
            "film_stereo",
            "podcast_broadcast",
            "live_stream_master"
        ]
    );
    let one = work.cli("mixer_presets", json!({"preset":"podcast_broadcast"}));
    assert_eq!(one["presets"].as_array().unwrap().len(), 1);
    assert_eq!(one["presets"][0]["name"], "podcast_broadcast");

    // Strict rejection of top-level unknown field, nested unknown fields, and invalid resource_mode.
    for (bad_payload, needle) in [
        (json!({"source":source,"output":work.file("bad1.wav"),"bogus":1}), "bogus"),
        (json!({"source":source,"output":work.file("bad2.wav"),"gate":{"threshold_db":-40,"bogus_gate":1}}), "bogus_gate"),
        (json!({"source":source,"output":work.file("bad3.wav"),"eq":{"bands":[{"kind":"peaking","frequency_hz":1000,"bogus_band":1}]}}), "bogus_band"),
        (json!({"source":source,"output":work.file("bad4.wav"),"buses":[{"name":"P","bogus_bus":1}]}), "bogus_bus"),
        (json!({"source":source,"output":work.file("bad5.wav"),"resource_mode":"YOLO"}), "resource mode"),
    ] {
        let rejected = work
            .command()
            .args(["--studio-audio-mixer", &bad_payload.to_string()])
            .output()
            .unwrap();
        assert!(!rejected.status.success(), "expected rejection for {bad_payload}");
        let reason = String::from_utf8_lossy(&rejected.stderr);
        assert!(reason.contains(needle), "expected {needle:?} in {reason:?}");
    }

    let server = Server::start(&work);
    // Verify strict MCP tools/list schemas (additionalProperties: false on root and nested objects).
    let list = server.rpc("tools/list", json!({}));
    let tools = list["tools"].as_array().unwrap();
    for tool_name in ["studio_audio_mixer", "mixer_widgets", "mixer_presets"] {
        let schema = &tools
            .iter()
            .find(|t| t["name"] == tool_name)
            .unwrap_or_else(|| panic!("missing MCP tool {tool_name}"))["inputSchema"];
        assert_eq!(schema["additionalProperties"], json!(false), "{tool_name} root additionalProperties");
        if tool_name != "mixer_presets" {
            for nested in ["eq", "gate", "compressor", "sidechain", "de_esser", "limiter"] {
                assert_eq!(
                    schema["properties"][nested]["additionalProperties"],
                    json!(false),
                    "{tool_name}.{nested} additionalProperties"
                );
            }
            assert_eq!(
                schema["properties"]["tracks"]["items"]["additionalProperties"],
                json!(false),
                "{tool_name}.tracks[] additionalProperties"
            );
            assert_eq!(
                schema["properties"]["buses"]["items"]["additionalProperties"],
                json!(false),
                "{tool_name}.buses[] additionalProperties"
            );
        }
    }

    let mcp_output = work.file("voice-mcp.wav");
    let mcp_monitor = work.file("voice-mcp-monitor.wav");
    let mut mcp_request = request;
    mcp_request["output"] = json!(mcp_output);
    mcp_request["monitor_output"] = json!(mcp_monitor);
    let mcp = server.tool("studio_audio_mixer", mcp_request);
    assert_eq!(mcp["output"], json!(mcp_output));
    assert!(mcp_monitor.is_file());
    assert_eq!(mcp["detail"]["policy"]["resource_mode"], "yolo");
    assert_eq!(mcp["detail"]["policy"]["software_caps_lifted"], true);
    let listed = server.tool("mixer_presets", json!({}));
    assert_eq!(listed["presets"].as_array().unwrap().len(), 6);

    // MCP must strictly reject input: null and unknown nested properties.
    let null_err = server.rpc("tools/call", json!({"name": "studio_audio_mixer", "arguments": {"input": null}}));
    assert_eq!(null_err["isError"], json!(true), "{null_err}");
    let bad_nested = server.rpc(
        "tools/call",
        json!({"name": "studio_audio_mixer", "arguments": {"source": source, "output": work.file("mcp-bad.wav"), "de_esser": {"bogus_ds": 1}}}),
    );
    assert_eq!(bad_nested["isError"], json!(true), "{bad_nested}");
}

fn wave_mono(path: &Path) {
    let rate = 48_000u32;
    let frames = 8192usize;
    let mut bytes = Vec::with_capacity(44 + frames * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + frames as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(frames as u32 * 2).to_le_bytes());
    for index in 0..frames {
        let s = ((2.0 * std::f64::consts::PI * 1000.0 * index as f64 / rate as f64).sin()
            * 16_000.0)
            .round() as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn wave_symmetric_sine(path: &Path, freq_hz: f64) {
    let rate = 48_000u32;
    let frames = 24_000usize;
    let mut bytes = Vec::with_capacity(44 + frames * 4);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
    for index in 0..frames {
        let s = ((2.0 * std::f64::consts::PI * freq_hz * index as f64 / rate as f64).sin()
            * 19_660.0)
            .round() as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn wave_pcm_f64(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut at = 12;
    let mut audio_format = 1u16;
    let mut bits_per_sample = 16u16;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = at + 8;
        assert!(body + len <= bytes.len());
        match &bytes[at..at + 4] {
            b"fmt " if len >= 16 => {
                audio_format = u16::from_le_bytes([bytes[body], bytes[body + 1]]);
                bits_per_sample = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
                if audio_format == 0xFFFE && len >= 40 {
                    audio_format = u16::from_le_bytes([bytes[body + 24], bytes[body + 25]]);
                }
            }
            b"data" => data = Some(&bytes[body..body + len]),
            _ => {}
        }
        at = body + len + (len % 2);
    }
    let raw = data.unwrap_or_else(|| panic!("{} has no data chunk", path.display()));
    match (audio_format, bits_per_sample) {
        (1, 16) => raw
            .chunks_exact(2)
            .map(|b| f64::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
            .collect(),
        (1, 24) => raw
            .chunks_exact(3)
            .map(|b| {
                let sign = if b[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                f64::from(i32::from_le_bytes([b[0], b[1], b[2], sign])) / 8_388_608.0
            })
            .collect(),
        (1, 32) => raw
            .chunks_exact(4)
            .map(|b| f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0)
            .collect(),
        (3, 32) => raw
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        other => panic!("unsupported WAV format {other:?} in {}", path.display()),
    }
}
#[test]
fn mixer_remediation_regressions_sidechain_false_atomic_monitor_mixed_channels_and_workstation_rack() {
    let work = Work::new();
    let loud = work.file("loud.wav");
    let mono = work.file("mono.wav");
    let sym_3k = work.file("sym-3k.wav");
    wave(&loud, 0);
    wave_mono(&mono);
    wave_symmetric_sine(&sym_3k, 3000.0);

    // 1. P1-1 regression: sidechain_enabled: false and sidechain: {"enabled": false}
    //    must NOT enable a 4:1 compressor or attenuate clean audio.
    let clean_out = work.file("clean.wav");
    let clean = work.cli(
        "studio_audio_mixer",
        json!({"source": loud, "output": clean_out}),
    );
    let clean_rms = clean["detail"]["rms_db"].as_f64().unwrap();
    assert_eq!(clean["detail"]["track_reductions"][0]["compressor_reduction_db"], 0.0);

    let sc_flat_false = work.cli(
        "studio_audio_mixer",
        json!({"source": loud, "output": work.file("sc-flat-false.wav"), "sidechain_enabled": false}),
    );
    assert_eq!(
        sc_flat_false["detail"]["track_reductions"][0]["compressor_reduction_db"],
        0.0,
        "sidechain_enabled: false must not engage a compressor"
    );
    assert!(
        (sc_flat_false["detail"]["rms_db"].as_f64().unwrap() - clean_rms).abs() < 0.05,
        "sidechain_enabled: false must preserve clean audio RMS"
    );

    let sc_obj_false = work.cli(
        "studio_audio_mixer",
        json!({"source": loud, "output": work.file("sc-obj-false.wav"), "sidechain": {"enabled": false}}),
    );
    assert_eq!(
        sc_obj_false["detail"]["track_reductions"][0]["compressor_reduction_db"],
        0.0,
        "sidechain: {{enabled: false}} must not engage a compressor"
    );
    assert!(
        (sc_obj_false["detail"]["rms_db"].as_f64().unwrap() - clean_rms).abs() < 0.05,
        "sidechain: {{enabled: false}} must preserve clean audio RMS"
    );

    // 2. P2-1 regression: invalid/existing `output` must NOT leave an orphan `monitor_output` file.
    let orphan_mon = work.file("orphan-monitor.wav");
    let fail = work
        .command()
        .args([
            "--studio-audio-mixer",
            &json!({
                "source": loud,
                "output": clean_out, // already exists!
                "monitor_output": orphan_mon,
                "buses": [
                    {"name": "Program", "destination": "output", "channels": 2},
                    {"name": "Cue", "destination": "monitor", "channels": 2}
                ],
                "routes": [{"bus": 0}, {"bus": 1}]
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!fail.status.success(), "existing output path must fail");
    assert!(
        !orphan_mon.exists(),
        "failed output validation must not leave an orphan monitor_output WAV"
    );

    // 3. P2-2 regression: mixing a 1-channel mono WAV with a 2-channel stereo WAV succeeds.
    let mixed_ch_out = work.file("mixed-mono-stereo.wav");
    let mixed = work.cli(
        "studio_audio_mixer",
        json!({
            "tracks": [
                {"source": mono, "name": "MonoVoice", "pan": 1.0},
                {"source": loud, "name": "StereoBed", "gain_db": -6.0}
            ],
            "output": mixed_ch_out
        }),
    );
    assert_eq!(mixed["output"], json!(mixed_ch_out));
    assert!(wave_samples(&mixed_ch_out).1);

    // 4. P2-4 workstation features + strict closed schema validation on new nested objects.
    let ws_out = work.file("workstation.wav");
    let ws = work.cli(
        "studio_audio_mixer",
        json!({
            "vca_groups": [{"name": "BandVCA", "gain_db": -3.0, "mute": false}],
            "buses": [
                {"name": "Program", "destination": "output", "channels": 2, "stereo_width": 1.1},
                {
                    "name": "HallAux",
                    "destination": "aux",
                    "channels": 2,
                    "aux_fx": {"kind": "reverb", "decay_seconds": 1.0, "wet": 1.0},
                    "routes": [{"bus": 0, "level_db": -12.0, "tap": "post_fader"}]
                }
            ],
            "tracks": [
                {
                    "source": loud,
                    "name": "Lead",
                    "input_trim_db": 1.0,
                    "polarity_invert": false,
                    "mid_side": true,
                    "vca_group": 0,
                    "dynamic_eq": [{"frequency_hz": 2500.0, "q": 2.0, "threshold_db": -24.0, "ratio": 3.0, "range_db": -6.0, "channel": "mid"}],
                    "transient_shaper": {"attack_db": 3.0, "sustain_db": -2.0},
                    "multiband": {"low_crossover_hz": 250.0, "high_crossover_hz": 3500.0},
                    "automation": [{"target": "gain_db", "curve": "smooth_step", "points": [{"time_seconds": 0.0, "value": -6.0}, {"time_seconds": 0.15, "value": 0.0}]}],
                    "routes": [{"bus": 0, "level_db": 0.0}, {"bus": 1, "level_db": -6.0}]
                }
            ],
            "output": ws_out,
            "resource_mode": "yolo"
        }),
    );
    assert_eq!(ws["output"], json!(ws_out));
    assert!(ws["detail"]["simd_backend"].as_str().is_some());
    assert_eq!(ws["detail"]["pdc_latency_frames"], 0);
    assert!(wave_samples(&ws_out).1);

    // Unknown nested fields in new workstation objects must be strictly rejected.
    for (bad, needle) in [
        (json!({"source": loud, "output": work.file("b-dyneq.wav"), "dynamic_eq": [{"bogus_deq": 1}]}), "bogus_deq"),
        (json!({"source": loud, "output": work.file("b-ts.wav"), "transient_shaper": {"bogus_ts": 1}}), "bogus_ts"),
        (json!({"source": loud, "output": work.file("b-mb.wav"), "multiband": {"bogus_mb": 1}}), "bogus_mb"),
        (json!({"source": loud, "output": work.file("b-vca.wav"), "vca_groups": [{"bogus_vca": 1}]}), "bogus_vca"),
    ] {
        let rej = work
            .command()
            .args(["--studio-audio-mixer", &bad.to_string()])
            .output()
            .unwrap();
        assert!(!rej.status.success(), "expected strict rejection for {bad}");
        assert!(
            String::from_utf8_lossy(&rej.stderr).contains(needle),
            "expected {needle} in stderr"
        );
    }

    // 5. Bus-to-bus routing fader regression (P1-1):
    //    Submix (-6 dB) -> post_fader (0 dB) -> Program must output -6.00 dB relative to clean,
    //    and Submix (-6 dB) -> pre_fader (0 dB) -> Program must output 0.00 dB relative to clean.
    let post_bus_out = work.file("bus-post-fader.wav");
    let post_bus = work.cli(
        "studio_audio_mixer",
        json!({
            "buses": [
                {
                    "name": "Submix",
                    "destination": "submix",
                    "channels": 2,
                    "gain_db": -6.0,
                    "routes": [{"bus": 1, "level_db": 0.0, "tap": "post_fader"}]
                },
                {
                    "name": "Program",
                    "destination": "output",
                    "channels": 2,
                    "gain_db": 0.0
                }
            ],
            "tracks": [
                {
                    "source": loud,
                    "name": "Lead",
                    "routes": [{"bus": 0, "level_db": 0.0, "tap": "post_fader"}]
                }
            ],
            "output": post_bus_out
        }),
    );
    let post_bus_delta = post_bus["detail"]["rms_db"].as_f64().unwrap() - clean_rms;
    assert!(
        (post_bus_delta - (-6.0)).abs() < 0.02,
        "CLI post_fader bus-to-bus (-6 dB Submix) must output -6.00 dB, got {post_bus_delta:.3} dB"
    );

    let pre_bus_out = work.file("bus-pre-fader.wav");
    let pre_bus = work.cli(
        "studio_audio_mixer",
        json!({
            "buses": [
                {
                    "name": "Submix",
                    "destination": "submix",
                    "channels": 2,
                    "gain_db": -6.0,
                    "routes": [{"bus": 1, "level_db": 0.0, "tap": "pre_fader"}]
                },
                {
                    "name": "Program",
                    "destination": "output",
                    "channels": 2,
                    "gain_db": 0.0
                }
            ],
            "tracks": [
                {
                    "source": loud,
                    "name": "Lead",
                    "routes": [{"bus": 0, "level_db": 0.0, "tap": "post_fader"}]
                }
            ],
            "output": pre_bus_out
        }),
    );
    let pre_bus_delta = pre_bus["detail"]["rms_db"].as_f64().unwrap() - clean_rms;
    assert!(
        pre_bus_delta.abs() < 0.02,
        "CLI pre_fader bus-to-bus (-6 dB Submix) must output 0.00 dB, got {pre_bus_delta:.3} dB"
    );

    // 6. Mid-Side + Dynamic EQ Mid target symmetry regression (P2-1):
    //    Symmetric L==R 3 kHz input with mid_side: true + dynamic_eq(channel: "mid")
    //    must actively attenuate both channels identically with zero L/R imbalance.
    let ms_dyneq_out = work.file("ms-dyneq-sym.wav");
    let ms_dyneq = work.cli(
        "studio_audio_mixer",
        json!({
            "source": sym_3k,
            "mid_side": true,
            "dynamic_eq": [{
                "frequency_hz": 3000.0,
                "q": 2.0,
                "threshold_db": -30.0,
                "ratio": 8.0,
                "range_db": -10.0,
                "attack_ms": 1.0,
                "release_ms": 40.0,
                "channel": "mid"
            }],
            "output": ms_dyneq_out
        }),
    );
    let ms_raw = wave_pcm_f64(&ms_dyneq_out);
    assert!(!ms_raw.is_empty());
    let half = (ms_raw.len() / 2) & !1;
    let max_lr_imbalance = ms_raw[half..]
        .chunks_exact(2)
        .map(|pair| (pair[0] - pair[1]).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_lr_imbalance < 1e-4,
        "mid_side=true + dynamic_eq(mid) must preserve L==R symmetry on symmetric input, max sample diff={max_lr_imbalance}"
    );
    assert!(
        ms_dyneq["detail"]["rms_db"].as_f64().unwrap() < -14.0,
        "mid_side=true + dynamic_eq(mid) must attenuate loud 3 kHz Mid tone, got {:?}",
        ms_dyneq["detail"]["rms_db"]
    );
}

#[test]
fn studio_audio_mixer_widget_actions_hardware_monitoring_workers_spatial_and_compute_e2e() {
    let work = Work::new();
    let tone_a = work.file("tone-a.wav");
    let tone_b = work.file("tone-b.wav");
    let tone_c = work.file("tone-c.wav");
    let tone_d = work.file("tone-d.wav");
    wave_symmetric_sine(&tone_a, 440.0);
    wave_symmetric_sine(&tone_b, 880.0);
    wave_symmetric_sine(&tone_c, 1320.0);
    wave_symmetric_sine(&tone_d, 1760.0);

    // 1. Discover real OS audio monitoring endpoints and built-in DSP plugins via CLI.
    let dev_list = work.cli("mixer_widgets", json!({"action": "list_monitor_devices"}));
    assert_eq!(dev_list["action"], "list_monitor_devices");
    assert!(dev_list["devices"].is_array());
    let has_os_audio = dev_list["device_count"].as_u64().unwrap_or(0) > 0;

    let plugin_list = work.cli("mixer_widgets", json!({"action": "list_plugins"}));
    assert_eq!(plugin_list["action"], "list_plugins");
    assert!(plugin_list["plugin_count"].as_u64().unwrap_or(0) >= 6);

    // 2. Configure persisted mixer widget state, verify Basic vs Professional gating,
    //    and confirm persistence across separate CLI processes.
    let init_state = work.cli("mixer_widgets", json!({"action": "state"}));
    assert_eq!(init_state["state"], "idle");
    assert_eq!(init_state["mode"], "basic");
    assert_eq!(init_state["track_count"], 0);
    assert!(init_state["loudness_lufs"].is_null());

    let added = work.cli(
        "mixer_widgets",
        json!({"action": "configure", "add_track": true, "fader_db": -3.5, "solo": true}),
    );
    assert_eq!(added["state"], "mixing");
    assert_eq!(added["track_count"], 1);
    assert_eq!(added["tracks"][0]["fader_db"], -3.5);
    assert_eq!(added["tracks"][0]["solo"], true);

    // Professional control in basic mode MUST be refused and must NOT mutate persisted state.
    let pro_refused = work
        .command()
        .args([
            "--mixer-widgets",
            &json!({"action": "configure", "compressor": true}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!pro_refused.status.success());
    assert!(
        String::from_utf8_lossy(&pro_refused.stderr).contains("professional"),
        "expected professional-mode refusal: {}",
        String::from_utf8_lossy(&pro_refused.stderr)
    );

    // Switch to professional mode and configure dynamics; verify persistence on fresh CLI read.
    let pro_cfg = work.cli(
        "mixer_widgets",
        json!({
            "action": "configure",
            "mode": "professional",
            "equalizer": true,
            "compressor": true,
            "sync_offset_ms": 12.5
        }),
    );
    assert_eq!(pro_cfg["mode"], "professional");
    assert_eq!(pro_cfg["tracks"][0]["equalizer"], true);
    assert_eq!(pro_cfg["tracks"][0]["compressor"], true);
    assert_eq!(pro_cfg["tracks"][0]["sync_offset_ms"], 12.5);

    // 3. Execute declared `monitor_mix` and `reset_mixer_controls` actions end-to-end!
    if has_os_audio {
        let mon_res = work.cli(
            "mixer_widgets",
            json!({
                "action": "monitor_mix",
                "source": tone_a,
                "monitor_duration_ms": 40
            }),
        );
        assert_eq!(mon_res["action"], "monitor_mix");
        assert_eq!(mon_res["state"], "monitored");
        assert_eq!(mon_res["monitoring"], true);
        assert!(mon_res["loudness_lufs"].as_f64().is_some());
        assert_eq!(mon_res["monitor_playback"]["delivered_to_hardware"], true);
        assert!(
            mon_res["monitor_playback"]["frames_written"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "expected hardware frames written: {mon_res}"
        );

        let stopped = work.cli("mixer_widgets", json!({"action": "stop_monitor"}));
        assert_eq!(stopped["monitoring"], false);
        assert_eq!(stopped["state"], "mixing");
    }

    // Scoped failure isolation: unknown or disabled monitoring device MUST fail cleanly.
    for bad_dev in ["Disabled", "Nonexistent Monitor Device 9999"] {
        let bad_mon = work
            .command()
            .args([
                "--mixer-widgets",
                &json!({"action": "monitor_mix", "monitor_device": bad_dev}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(!bad_mon.status.success(), "expected refusal for monitor_device={bad_dev}");
    }

    // Reset mixer controls restores idle/basic/0 tracks/null loudness.
    let reset = work.cli("mixer_widgets", json!({"action": "reset_mixer_controls"}));
    assert_eq!(reset["action"], "reset_mixer_controls");
    assert_eq!(reset["reset_controls"], true);
    assert_eq!(reset["state"], "idle");
    assert_eq!(reset["mode"], "basic");
    assert_eq!(reset["monitoring"], false);
    assert_eq!(reset["track_count"], 0);
    assert!(reset["loudness_lufs"].is_null());

    // Confirm reset persisted cleanly on a fresh process.
    let after_reset = work.cli("mixer_widgets", json!({"action": "state"}));
    assert_eq!(after_reset["state"], "idle");
    assert_eq!(after_reset["track_count"], 0);

    // 4. F-004 regression: `workers` reports actual admitted workers (1 for 1-track/1-bus mix),
    //    NOT host CPU core capacity; scales truthfully on multi-track mixes.
    let single_out = work.file("workers-single.wav");
    let single = work.cli(
        "studio_audio_mixer",
        json!({"source": tone_a, "output": single_out}),
    );
    assert_eq!(
        single["detail"]["workers"].as_u64(),
        Some(1),
        "1-track/1-bus mix must report workers=1, not core capacity: {}",
        single["detail"]
    );
    assert_eq!(single["detail"]["active_workers"].as_u64(), Some(1));
    assert_eq!(single["detail"]["track_workers_admitted"].as_u64(), Some(1));
    let cap = single["detail"]["worker_capacity"].as_u64().unwrap();
    assert!(cap >= 1);

    let multi_out = work.file("workers-multi.wav");
    let multi = work.cli(
        "studio_audio_mixer",
        json!({
            "tracks": [
                {"source": tone_a, "name": "T1", "gain_db": -12.0},
                {"source": tone_b, "name": "T2", "gain_db": -12.0},
                {"source": tone_c, "name": "T3", "gain_db": -12.0},
                {"source": tone_d, "name": "T4", "gain_db": -12.0}
            ],
            "output": multi_out
        }),
    );
    let expected_multi = cap.min(4).max(1);
    assert_eq!(multi["detail"]["workers"].as_u64(), Some(expected_multi));
    assert_eq!(
        multi["detail"]["track_workers_admitted"].as_u64(),
        Some(expected_multi)
    );

    // 5. F-002 + F-005 E2E: Linear Phase EQ + Brickwall HPF + Spectral Dynamic EQ +
    //    Built-in Tape Saturator plugin + 7.1.4 Immersive Bed + Binaural HRTF Monitor +
    //    Heterogeneous Compute & Single-Counted Unified Memory Receipt + Hardware Monitor Delivery.
    let spatial_out = work.file("immersive-714.wav");
    let mut spatial_req = json!({
        "buses": [
            {
                "name": "BinauralCue",
                "destination": "monitor",
                "layout": "binaural",
                "downmix": {"mode": "binaural"}
            },
            {
                "name": "Immersive714",
                "destination": "output",
                "layout": "7.1.4"
            }
        ],
        "tracks": [
            {
                "source": tone_a,
                "name": "SkyLead",
                "eq": {
                    "phase_mode": "linear_phase",
                    "linear_phase_taps": 129,
                    "high_pass_hz": 120.0,
                    "high_pass_slope": "brickwall",
                    "bands": [{"kind": "peaking", "frequency_hz": 2500.0, "gain_db": 2.0, "q": 1.2}]
                },
                "spectral_dynamic_eq": [{
                    "frequency_hz": 1500.0,
                    "q": 1.5,
                    "threshold_db": -24.0,
                    "ratio": 4.0,
                    "range_db": -8.0,
                    "tilt_db_per_oct": 0.0
                }],
                "plugins": [{
                    "id": "builtin:tape_saturator",
                    "bypass": false,
                    "mix": 0.8,
                    "params": {"drive": 2.5}
                }],
                "spatial_object": {
                    "azimuth_deg": 40.0,
                    "elevation_deg": 45.0,
                    "distance": 1.0,
                    "spread": 0.0
                },
                "routes": [
                    {"bus": 0, "level_db": 0.0},
                    {"bus": 1, "level_db": 0.0}
                ]
            }
        ],
        "compute_backend": "auto",
        "output": spatial_out
    });
    if has_os_audio {
        spatial_req["monitor_to_device"] = json!(true);
        spatial_req["monitor_duration_ms"] = json!(40);
    }
    let spatial = work.cli("studio_audio_mixer", spatial_req);
    let spatial_wav_bytes = fs::read(&spatial_out).expect("7.1.4 output wav exists");
    assert_eq!(&spatial_wav_bytes[..4], b"RIFF");
    let wav_channels = u16::from_le_bytes([spatial_wav_bytes[22], spatial_wav_bytes[23]]);
    assert_eq!(wav_channels, 12, "written 7.1.4 WAV file must carry 12 channels");
    assert_eq!(spatial["detail"]["spatial_output_layout"], "7.1.4");
    assert_eq!(spatial["detail"]["spatial_monitor_layout"], "binaural");
    assert!(spatial["detail"]["pdc_latency_frames"].as_u64().unwrap_or(0) >= 64);
    assert_eq!(spatial["detail"]["plugin_reports"][0]["id"], "builtin:tape_saturator");
    assert_eq!(spatial["detail"]["plugin_reports"][0]["abi"], "builtin");
    let cr = &spatial["detail"]["compute_receipt"];
    let exec_dev = cr["executed_device"].as_str().unwrap_or("");
    assert!(
        exec_dev.contains("gpu_compute") || exec_dev.starts_with("cpu"),
        "unexpected executed_device in compute_receipt: {cr}"
    );
    assert!(
        !cr["operation_receipts"].as_array().unwrap_or(&Vec::new()).is_empty(),
        "compute_receipt must carry per-operation receipts: {cr}"
    );
    assert!(cr["vector_width_bits"].as_u64().unwrap_or(0) >= 64);
    assert!(cr["effective_memory_bytes"].as_u64().unwrap_or(0) > 0);
    if cr["unified_memory"].as_bool() == Some(true) {
        assert!(
            cr["effective_memory_bytes"].as_u64().unwrap()
                <= cr["system_memory_bytes"].as_u64().unwrap().max(1),
            "unified memory must be single-counted in compute receipt: {cr}"
        );
    }
    if has_os_audio {
        assert_eq!(
            spatial["detail"]["monitor_playback"]["delivered_to_hardware"],
            true
        );
    }

    // 6. Verify MCP JSON-RPC parity for widget actions (`configure`, `monitor_mix`, `reset_mixer_controls`).
    let server = Server::start(&work);
    let mcp_cfg = server.tool(
        "mixer_widgets",
        json!({"action": "configure", "mode": "professional", "add_track": true, "fader_db": -2.0, "limiter": true}),
    );
    assert_eq!(mcp_cfg["mode"], "professional");
    assert_eq!(mcp_cfg["track_count"], 1);
    assert_eq!(mcp_cfg["tracks"][0]["limiter"], true);
    if has_os_audio {
        let mcp_mon = server.tool(
            "mixer_widgets",
            json!({"action": "monitor_mix", "monitor_duration_ms": 30}),
        );
        assert_eq!(mcp_mon["monitoring"], true);
        assert_eq!(mcp_mon["state"], "monitored");
        assert_eq!(mcp_mon["monitor_playback"]["delivered_to_hardware"], true);
    }
    let mcp_reset = server.tool("mixer_widgets", json!({"action": "reset_mixer_controls"}));
    assert_eq!(mcp_reset["reset_controls"], true);
    assert_eq!(mcp_reset["state"], "idle");
    assert_eq!(mcp_reset["track_count"], 0);
}

#[test]
fn mixer_reset_surfaces_persistence_errors_and_unrelated_widget_drift_never_blocks_cli_or_headless() {
    let work = Work::new();

    // 1. Corrupt an unrelated shipped widget declaration inside a fresh CWD
    //    (simulating drifted/stale UI declaration files on disk) and verify that
    //    CLI mixer operations AND headless --serve startup STILL succeed (closure-gate eradication).
    let broken_widgets = work.file("design").join("widgets");
    fs::create_dir_all(&broken_widgets).unwrap();
    fs::write(
        broken_widgets.join("widget.disc-library.capture-studio.dzv3"),
        "{ this is intentionally corrupt non-safety declaration JSON",
    )
    .unwrap();

    let out = work
        .command()
        .current_dir(work.file(""))
        .args([
            "--mixer-widgets",
            r#"{"action":"list_plugins"}"#,
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CLI mixer operation must not be blocked by unrelated drifted widget declaration: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let plugins_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(plugins_json["plugin_count"].as_u64().unwrap_or(0) >= 8);

    // Headless server startup in the same drifted-widget directory must still bind and serve mixer ops.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = work
        .command()
        .current_dir(work.file(""))
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut first_line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut first_line)
        .unwrap();
    let _ = child.kill();
    let _ = child.wait();
    assert_eq!(
        first_line.trim(),
        format!("http://127.0.0.1:{port}/mcp"),
        "headless server must start even when an unrelated widget declaration on disk is corrupt"
    );

    // 2. Corrupt studio.json so persisting reset_mixer_controls fails; the public action
    //    must return a truthful error rather than claiming reset_controls: true.
    let studio_json = work.file("studio.json");
    fs::write(&studio_json, "{ corrupt json for studio.json").unwrap();
    let bad_reset = work
        .command()
        .args([
            "--mixer-widgets",
            r#"{"action":"reset_mixer_controls"}"#,
        ])
        .output()
        .unwrap();
    assert!(
        !bad_reset.status.success(),
        "reset_mixer_controls must fail honestly when studio.json cannot be loaded/saved; stdout={}",
        String::from_utf8_lossy(&bad_reset.stdout)
    );
}
