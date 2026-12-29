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
impl Work {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("studio-media-{}-{stamp}", std::process::id()));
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
    while std::time::Instant::now() < deadline {
        let status = server.tool("render_queue", json!({"action":"watch_status"}));
        assert_eq!(
            status["directory"],
            json!(folder.canonicalize().unwrap()),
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
        std::thread::sleep(Duration::from_millis(150));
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
    fn tool(&self, name: &str, input: Value) -> Value {
        self.call(name, json!({"input":input.to_string()}))
    }
    fn call(&self, name: &str, arguments: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}}).to_string();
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
        let result = &envelope["result"];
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
    let started = std::time::Instant::now();
    let mut audible_since = None;
    loop {
        let sending = sender.call("studio_status", json!({}));
        if sending["capture"]["running"] != true {
            panic!(
                "Sender stopped early. {}",
                sender.call("capture_stop", json!({}))
            );
        }
        let status = receiver.call("studio_status", json!({}));
        if status["capture"]["running"] != true {
            panic!(
                "Receiver stopped early. {}",
                receiver.call("capture_stop", json!({}))
            );
        }
        // Local silence can fill the replay buffer before the network input
        // arrives. Retain a full second after the program meter sees signal.
        if status["audio_tracks"][0]["peak"].as_f64().unwrap_or(0.0) > 0.01 {
            audible_since.get_or_insert_with(std::time::Instant::now);
        }
        if status["replay"]["packet_count"].as_u64().unwrap() > 45
            && audible_since.is_some_and(|t| t.elapsed() >= Duration::from_secs(1))
        {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(40),
            "Receiver {status}. Sender {sending}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let sent = sender.call("capture_stop", json!({}));
    assert!(
        !sent["backend"].as_str().unwrap().contains("stream stopped"),
        "{sent}"
    );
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
    assert!(wave_samples(&returned).1, "The returned track is silent");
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
