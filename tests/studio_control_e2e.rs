//! Public Studio controls with isolated settings, real composition and local sockets.
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

fn data(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "studio-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let scene = |name: &str, color: &str| {
        json!({"name":name,"width":128,"height":96,
        "layers":[{"name":"Backdrop","source":{"kind":"color","id":color}},
            {"name":"Inset","source":{"kind":"color","id":"00FF00"},"x":48,"y":32,"width":32,"height":32}]})
    };
    fs::write(
        dir.join("capture-scenes"),
        json!({"version":1,"active":0,"scenes":[scene("Front","FF0000"),scene("Side","0000FF")]})
            .to_string(),
    )
    .unwrap();
    fs::write(dir.join("studio.json"),json!({"overrides":{"output.replay_buffer_enabled":false,"video.fps_num":15,"video.fps_den":1}}).to_string()).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    child.env("DISC_LIBRARY_DATA", dir);
    child
}

struct Server {
    child: Child,
    addr: String,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn new(dir: &Path) -> Self {
        Self::with_args(dir, &[])
    }
    fn with_args(dir: &Path, extra_args: &[&str]) -> Self {
        let mut cmd = process(dir);
        cmd.args(["--studio-remote", "0"]).args(extra_args);
        let mut child = cmd.stdout(Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = line
            .trim()
            .strip_prefix("ws://")
            .unwrap()
            .strip_suffix("/studio")
            .unwrap()
            .to_owned();
        assert!(addr.starts_with("127.0.0.1:"));
        Self {
            child,
            addr,
            key: fs::read_to_string(dir.join("server.key"))
                .unwrap()
                .trim()
                .into(),
        }
    }
    fn connect(&self, key: &str, expected: &str) -> Socket {
        let mut s = TcpStream::connect(&self.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(45))).unwrap();
        s.set_nodelay(true).unwrap();
        write!(s,"GET /studio HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive, Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {key}\r\n\r\n",self.addr).unwrap();
        let mut reader = BufReader::new(s);
        let mut headers = String::new();
        while !headers.ends_with("\r\n\r\n") {
            assert!(reader.read_line(&mut headers).unwrap() > 0);
        }
        assert!(headers.starts_with(expected), "{headers}");
        if expected.ends_with("101") {
            assert!(headers.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
        }
        Socket(reader)
    }
    fn client(&self) -> Socket {
        self.connect(&self.key, "HTTP/1.1 101")
    }
}
struct Socket(BufReader<TcpStream>);
impl Socket {
    fn send(&mut self, op: u8, bytes: &[u8]) {
        let mask = [7, 81, 13, 99];
        let mut frame = vec![op];
        if bytes.len() < 126 {
            frame.push(128 | bytes.len() as u8);
        } else if bytes.len() <= u16::MAX as usize {
            frame.push(254);
            frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
        } else {
            frame.push(255);
            frame.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        frame.extend(bytes.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.0.get_mut().write_all(&frame).unwrap();
    }
    fn read(&mut self, op: u8) -> Vec<u8> {
        let mut hdr = [0; 2];
        self.0.read_exact(&mut hdr).unwrap();
        assert_eq!(hdr[0], op);
        let len = match hdr[1] {
            126 => {
                self.0.read_exact(&mut hdr).unwrap();
                u16::from_be_bytes(hdr) as usize
            }
            127 => {
                let mut n = [0; 8];
                self.0.read_exact(&mut n).unwrap();
                u64::from_be_bytes(n) as usize
            }
            n => n as usize,
        };
        let mut bytes = vec![0; len];
        self.0.read_exact(&mut bytes).unwrap();
        bytes
    }
    fn request(&mut self, method: &str, params: Value) -> Value {
        let bytes =
            serde_json::to_vec(&json!({"jsonrpc":"2.0","id":37,"method":method,"params":params}))
                .unwrap();
        self.send(129, &bytes);
        let value: Value = serde_json::from_slice(&self.read(129)).unwrap();
        assert_eq!(value["id"], 37, "{value}");
        value
    }
    fn call(&mut self, method: &str, params: Value) -> Value {
        let mut reply = self.request(method, params);
        assert!(reply.get("result").is_some(), "{method}: {reply}");
        reply["result"].take()
    }
}

#[test]
fn saved_websocket_settings_and_the_paired_cli_share_one_studio() {
    let dir = data("paired");
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(dir.join("settings"), settings.join("\n")).unwrap();
    let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
    let (rpc, remote) = (reserve(), reserve());
    let port = rpc.local_addr().unwrap().port();
    let addr = remote.local_addr().unwrap();
    fs::write(
        dir.join("studio.json"),
        json!({"overrides":{
            "studio.remote_enabled":true,"studio.remote_port":addr.port()
        }})
        .to_string(),
    )
    .unwrap();
    drop((rpc, remote));
    let mut child = process(&dir)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut banner = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut banner)
        .unwrap();
    let server = Server {
        child,
        addr: addr.to_string(),
        key: fs::read_to_string(dir.join("server.key"))
            .unwrap()
            .trim()
            .to_owned(),
    };
    assert_eq!(banner.trim(), format!("http://127.0.0.1:{port}/mcp"));
    let connection = dir.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{}\n", server.key)).unwrap();
    let cli = |name: &str, args: Value| {
        let reply = process(&dir)
            .arg("--studio")
            .arg(&connection)
            .args([name, &args.to_string()])
            .output()
            .unwrap();
        assert!(
            reply.status.success(),
            "{}",
            String::from_utf8_lossy(&reply.stderr)
        );
        serde_json::from_slice::<Value>(&reply.stdout).unwrap()
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while cli("studio_status", json!({}))["remote"]["listening"] != true {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(60));
    }
    let mut socket = server.client();
    cli("scene_switch", json!({"scene":"Side"}));
    assert_eq!(
        socket.call("studio_status", json!({}))["scene"]["name"],
        "Side"
    );
    socket.call("scene_switch", json!({"scene":"Front"}));
    assert_eq!(cli("studio_status", json!({}))["scene"]["name"], "Front");
    assert_eq!(cli("studio_camera", json!({}))["status"], "disabled");
    cli(
        "settings_set",
        json!({"key":"studio.remote_enabled","value":false}),
    );
    while cli("studio_status", json!({}))["remote"]["listening"] == true {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(100));
    }
    assert!(TcpStream::connect(addr).is_err());
}

#[test]
fn authenticated_commands_and_shortcuts_share_recording_and_scene_state() {
    let dir = data("remote");
    let server = Server::new(&dir);
    server.connect("wrong", "HTTP/1.1 403");
    let mut client = server.client();
    client.send(1, br#"{"jsonrpc":"2.0","id":2,"#);
    client.send(137, b"ping");
    assert_eq!(client.read(138), b"ping");
    client.send(128, br#""method":"studio_status"}"#);
    let status: Value = serde_json::from_slice(&client.read(129)).unwrap();
    assert_eq!(status["result"]["scene"]["name"], "Front", "{status}");
    assert!(client.request("scene_switch", json!({"scene":"absent"}))["error"].is_object());
    assert!(client.request("settings_set", json!({}))["error"].is_object());
    assert_eq!(
        client.call("studio_hotkey", json!({"stroke":"Ctrl+Space"}))["results"][0]["name"],
        "Side"
    );
    let status = client.call("studio_hotkey", json!({"stroke":"Ctrl+Shift+I"}));
    assert_eq!(status["results"][0]["scene"]["name"], "Side");
    let started = client.call("capture_start", json!({"name":"session","scene":"Front"}));
    assert_eq!(started["running"], true);
    let mut second = server.client();
    assert!(second.request("capture_start", json!({}))["error"].is_object());
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let status = second.call("studio_status", json!({}));
        if status["capture"]["frames"].as_u64().unwrap_or_default() >= 2 {
            break;
        }
        assert!(
            Instant::now() < deadline && status["capture"]["running"] == true,
            "{status}"
        );
        thread::sleep(Duration::from_millis(80));
    }
    client.call("scene_switch", json!({"scene":"Side","transition":"cut"}));
    let stopped = second.call("studio_hotkey", json!({"stroke":"Ctrl+Shift+S"}));
    let file = stopped["results"][0]["output"].as_str().unwrap();
    assert!(fs::metadata(file).unwrap().len() > 128);
    assert_eq!(
        client.call("studio_status", json!({}))["capture"]["running"],
        false
    );
    assert!(client.request("capture_stop", json!({}))["error"].is_object());
    let refused = client.request("stream_start", json!({"endpoint":"invalid"}));
    assert!(refused["error"].is_object());
    assert_eq!(
        client.call("studio_status", json!({}))["scene"]["name"],
        "Side"
    );
    client.0.get_mut().write_all(&[129, 0]).unwrap();
    assert_eq!(client.read(136), 1002u16.to_be_bytes());
}

#[test]
fn a_slow_stream_handshake_does_not_block_other_studio_commands() {
    let dir = data("cancel");
    let server = Server::new(&dir);
    let mut control = server.client();
    let mut stream = server.client();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("rtmp://{}/live/slow", listener.local_addr().unwrap());
    let started =
        thread::spawn(move || stream.request("stream_start", json!({"endpoint":endpoint})));
    let deadline = Instant::now() + Duration::from_secs(15);
    let peer = loop {
        match listener.accept() {
            Ok((socket, _)) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10))
            }
            Err(e) => panic!("Stream did not connect. {e}"),
        }
    };
    assert_eq!(
        control.call("studio_status", json!({}))["stream"]["starting"],
        true
    );
    assert_eq!(
        control.call("scene_switch", json!({"scene":"Side"}))["name"],
        "Side"
    );
    let cancelled = control.call("studio_hotkey", json!({"stroke":"Ctrl+Shift+K"}));
    assert_eq!(cancelled["results"][0]["cancelling"], true);
    drop(peer);
    assert!(started.join().unwrap()["error"].is_object());
    assert_eq!(
        control.call("studio_status", json!({}))["stream"]["running"],
        false
    );
}

#[test]
fn collections_and_profiles_round_trip_and_switch_independently() {
    let dir = data("manager");
    let cli = |request: Value| {
        let out = process(&dir)
            .args(["--scene-collections", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    cli(json!({"action":"create","name":"Empty"}));
    let path = dir.join("input.json");
    let scene = |name: &str| json!({"name":name,"preserved_settings":{"width":128,"height":96},"items":[{"name":"Matte","kind":"color","source_id":"red"}]});
    fs::write(
        &path,
        json!({"name":"Set","version":1,"format":disc_library::scene_collections::STUDIO_FORMAT,
        "scenes":[scene("Preview"),scene("Live")],"active_scene":"Live"})
        .to_string(),
    )
    .unwrap();
    cli(json!({"action":"import","path":path}));
    cli(json!({"action":"duplicate","collection":"Set","new_name":"Copy"}));
    cli(json!({"action":"rename","collection":"Copy","new_name":"Alternate"}));
    let exported = dir.join("set.json");
    cli(json!({"action":"export","collection":"Alternate","path":exported}));
    cli(json!({"action":"import","name":"Restored","path":exported}));
    let scenes = cli(json!({"action":"show","collection":"Restored"}));
    assert_eq!(
        scenes["collection"]["scenes"],
        cli(json!({"action":"show","collection":"Set"}))["collection"]["scenes"]
    );
    cli(json!({"action":"profiles_create","profile":"Main"}));
    cli(json!({"action":"profiles_duplicate","profile":"Main","new_name":"Backup"}));
    cli(json!({"action":"profiles_rename","profile":"Backup","new_name":"Mobile"}));
    let profile = dir.join("profile.json");
    cli(json!({"action":"profiles_export","profile":"Mobile","path":profile}));
    cli(json!({"action":"profiles_import","name":"Travel","path":profile}));
    let server = Server::new(&dir);
    let mut client = server.client();
    client.call(
        "scene_collections",
        json!({"action":"switch","collection":"Restored"}),
    );
    let before = fs::read(dir.join("scene-collections").join("Restored.json")).unwrap();
    let applied = client.call(
        "scene_collections",
        json!({"action":"profiles_switch","profile":"Travel"}),
    );
    assert_eq!(
        applied["applied_settings"]["output.video_bitrate_kbps"],
        8000
    );
    assert_eq!(
        before,
        fs::read(dir.join("scene-collections").join("Restored.json")).unwrap()
    );
    assert!(client.request(
        "scene_collections",
        json!({"action":"switch","collection":"Missing"})
    )["error"]
        .is_object());
    let status = client.call("studio_status", json!({}));
    assert_eq!(status["workspace"]["collection"], "Restored");
    assert_eq!(status["workspace"]["profile"], "Travel");
    assert_eq!(status["scene"]["name"], "Live");
    assert_eq!(status["capture_settings"]["bitrate_kbps"], 8000);
    client.call(
        "scene_collections",
        json!({"action":"switch","collection":"Empty"}),
    );
    assert_eq!(
        client.call("studio_status", json!({}))["scene"]["name"],
        "Scene"
    );
}

#[test]
fn stream_commands_reach_a_loopback_video_receiver_without_an_implicit_recording() {
    let dir = data("stream");
    let server = Server::new(&dir);
    let mut client = server.client();
    assert!(client.request("stream_start", json!({"endpoint":"invalid"}))["error"].is_object());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("rtmp://{}/live/program", listener.local_addr().unwrap());
    let (sent, received) = std::sync::mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let mut hello = [0; 1537];
        s.read_exact(&mut hello).unwrap();
        assert_eq!(hello[0], 3);
        let mut response = vec![3];
        response.extend_from_slice(&[0; 1536]);
        response.extend_from_slice(&hello[1..]);
        s.write_all(&response).unwrap();
        s.read_exact(&mut hello[1..]).unwrap();
        let mut chunk = 128;
        let mut video = false;
        loop {
            let mut head = [0; 12];
            if s.read_exact(&mut head).is_err() {
                break;
            }
            assert_eq!(head[0] >> 6, 0);
            let len = u32::from_be_bytes([0, head[4], head[5], head[6]]) as usize;
            let mut payload = vec![0; len];
            for (i, part) in payload.chunks_mut(chunk).enumerate() {
                if i != 0 {
                    let mut marker = [0];
                    s.read_exact(&mut marker).unwrap();
                    assert_eq!(marker[0] >> 6, 3);
                }
                s.read_exact(part).unwrap();
            }
            match head[7] {
                1 => chunk = u32::from_be_bytes(payload[..4].try_into().unwrap()) as usize,
                20 => {
                    let mut reply = b"\x02\x00\x07_result\x00".to_vec();
                    reply.extend_from_slice(&1f64.to_be_bytes());
                    reply.extend_from_slice(&[5, 0]);
                    reply.extend_from_slice(&1f64.to_be_bytes());
                    s.write_all(&[3, 0, 0, 0, 0, 0, reply.len() as u8, 20, 0, 0, 0, 0])
                        .unwrap();
                    s.write_all(&reply).unwrap();
                }
                9 if !video && len > 5 && payload[1] == 1 => {
                    video = true;
                    sent.send(len).unwrap();
                }
                _ => {}
            }
        }
    });
    assert_eq!(
        client.call("stream_start", json!({"endpoint":endpoint}))["running"],
        true
    );
    assert!(received.recv_timeout(Duration::from_secs(15)).unwrap() > 5);
    let status = client.call("studio_status", json!({}));
    assert_eq!(status["stream"]["running"], true);
    assert_eq!(status["capture"]["running"], false);
    assert_eq!(client.call("stream_stop", json!({}))["stopped"], true);
    peer.join().unwrap();
    assert!(!dir.join("captures").exists());
    assert!(client.request("stream_stop", json!({}))["error"].is_object());
}

static VCAM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
#[test]
fn live_collection_switch_delivers_file_pixels_and_survives_local_errors() {
    use disc_os_ffi::vcam_win::{probe_windows_virtual_camera, WindowsVirtualCameraReader};
    let _guard = VCAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = data("camera-file");
    // A real binary PPM with two distinct halves. Its path, not the
    // interchange type tag, must reach the image decoder.
    let path = dir.join("chart.ppm");
    let mut bytes = b"P6\n128 96\n255\n".to_vec();
    for _ in 0..96 {
        bytes.extend([180, 67, 29].repeat(64));
        bytes.extend([41, 93, 197].repeat(64));
    }
    fs::write(&path, bytes).unwrap();
    let input = dir.join("collection.json");
    fs::write(
        &input,
        json!({
            "name":"Chart", "current_program_scene":"Picture", "scene_order":[{"name":"Picture"}],
            "sources":[
                {"id":"scene","name":"Picture","settings":{"width":128,"height":96,
                    "items":[{"name":"Card","visible":true,"width":128,"height":96}]}},
                {"id":"image_source","name":"Card","settings":{"file":path}}
            ]
        })
        .to_string(),
    )
    .unwrap();
    let import = process(&dir)
        .args([
            "--scene-collections",
            &json!({"action":"import","path":input}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        import.status.success(),
        "{}",
        String::from_utf8_lossy(&import.stderr)
    );
    let server = Server::new(&dir);
    let mut client = server.client();
    client.call("capture_start", json!({"name":"chart"}));
    client.call(
        "studio_camera",
        json!({"enabled":true,"preview_scene":"Side"}),
    );
    let mapping = probe_windows_virtual_camera().shared_mapping_name;
    let wait_for_pixels = |left: [u8; 3], right: [u8; 3]| {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(reader) = WindowsVirtualCameraReader::open_named(&mapping) {
                if let Some((w, h, _, pixels)) = reader.read_latest() {
                    let row = (h / 2 * w) as usize;
                    let sample = |x: u32| {
                        let offset = 4 * (row + x as usize);
                        &pixels[offset..offset + 3]
                    };
                    if sample(w / 4) == left && sample(3 * w / 4) == right {
                        break;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "Camera never delivered {left:?} / {right:?}"
            );
            thread::sleep(Duration::from_millis(20));
        }
    };
    wait_for_pixels([0, 0, 255], [0, 0, 255]);
    client.call(
        "scene_collections",
        json!({"action":"switch","collection":"Chart"}),
    );
    wait_for_pixels([29, 67, 180], [197, 93, 41]);
    assert!(
        client.request("studio_camera", json!({"source":"scene","scene":"Missing"}))["error"]
            .is_object()
    );
    assert!(client.request(
        "scene_collections",
        json!({"action":"switch","collection":"Missing"})
    )["error"]
        .is_object());
    let status = client.call("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], true);
    assert_eq!(
        status["workspace"]["virtual_camera"]["preview_scene"],
        "Picture"
    );
    assert_eq!(status["workspace"]["virtual_camera"]["source"], "program");
    client.call("studio_camera", json!({"enabled":false}));
    let stopped = client.call("capture_stop", json!({}));
    assert!(
        fs::metadata(stopped["output"].as_str().unwrap())
            .unwrap()
            .len()
            > 0
    );
}

#[cfg(windows)]
#[test]
fn missing_preview_image_is_local_and_recovers_during_recording() {
    use disc_os_ffi::vcam_win::{probe_windows_virtual_camera, WindowsVirtualCameraReader};
    let _guard = VCAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = data("preview-file");
    let path = dir.join("preview.ppm");
    let scene_path = dir.join("capture-scenes");
    let mut scenes: Value = serde_json::from_slice(&fs::read(&scene_path).unwrap()).unwrap();
    scenes["scenes"][1]["layers"] = json!([{
        "name": "Chart", "source": {"kind": "image", "id": path}
    }]);
    fs::write(scene_path, scenes.to_string()).unwrap();
    let server = Server::new(&dir);
    let mut client = server.client();
    client.call("capture_start", json!({"name":"preview"}));
    client.call(
        "studio_camera",
        json!({"enabled":true, "source":"preview", "preview_scene":"Side"}),
    );
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let camera = client.call("studio_camera", json!({}));
        if camera["status"].as_str().unwrap().contains("unavailable") {
            assert_eq!(camera["ipc_frames"], 0, "{camera}");
            assert_eq!(camera["os_sink_active"], false);
            break;
        }
        assert!(Instant::now() < deadline, "{camera}");
        thread::sleep(Duration::from_millis(20));
    }
    let status = client.call("studio_status", json!({}));
    assert_eq!(status["remote"]["listening"], true);
    assert_eq!(status["capture"]["running"], true);
    assert_eq!(status["scene"]["name"], "Front");

    let mut chart = b"P6\n128 96\n255\n".to_vec();
    chart.extend([182, 94, 39].repeat(128 * 96));
    fs::write(path, chart).unwrap();
    let mapping = probe_windows_virtual_camera().shared_mapping_name;
    for (bus, bgr) in [("preview", [39, 94, 182]), ("program", [0, 0, 255])] {
        client.call("studio_camera", json!({"source":bus}));
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(reader) = WindowsVirtualCameraReader::open_named(&mapping) {
                if let Some((128, 96, _, pixels)) = reader.read_latest() {
                    if pixels[..3] == bgr {
                        break;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "{bus}: {}",
                client.call("studio_status", json!({}))
            );
            thread::sleep(Duration::from_millis(20));
        }
    }
    client.call("studio_camera", json!({"enabled":false}));
    let stopped = client.call("capture_stop", json!({}));
    assert!(stopped["frames"].as_u64().unwrap() > 1, "{stopped}");
    assert!(
        fs::metadata(stopped["output"].as_str().unwrap())
            .unwrap()
            .len()
            > 0
    );
}

#[cfg(windows)]
#[test]
fn program_camera_publishes_composed_pixels_and_reports_device_separately() {
    let _vcam_guard = VCAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use disc_os_ffi::vcam_win::{probe_windows_virtual_camera, WindowsVirtualCameraReader};
    let mapping = probe_windows_virtual_camera().shared_mapping_name;
    let dir = data("camera");
    let mut settings: Value =
        serde_json::from_slice(&fs::read(dir.join("studio.json")).unwrap()).unwrap();
    settings["overrides"]["stream.max_buffer_frames"] = json!(1);
    fs::write(dir.join("studio.json"), settings.to_string()).unwrap();
    let server = Server::new(&dir);
    let mut client = server.client();
    client.call("capture_start", json!({"name":"camera"}));
    client.call("studio_camera", json!({"enabled":true}));
    let deadline = Instant::now() + Duration::from_secs(20);
    let frame = |client: &mut Socket, color: [u8; 3]| loop {
        if let Ok(reader) = WindowsVirtualCameraReader::open_named(&mapping) {
            if let Some((w, h, _, pixels)) = reader.read_latest() {
                assert_eq!((w, h), (128, 96));
                let mid = (48 * 128 + 64) * 4;
                if pixels[..3] == color {
                    assert_eq!(&pixels[mid..mid + 3], &[0, 255, 0]);
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "Missing composed camera frame {color:?}: {}",
            client.call("studio_status", json!({}))
        );
        thread::sleep(Duration::from_millis(20));
    };
    frame(&mut client, [0, 0, 255]);
    client.call("scene_switch", json!({"scene":"Side","transition":"cut"}));
    frame(&mut client, [255, 0, 0]);
    let status = client.call("studio_camera", json!({}));
    eprintln!("Program camera status {status}");
    assert!(status["ipc_frames"].as_u64().unwrap() > 0, "{status}");
    assert!(status["ring_frames"].as_u64().unwrap() > 0, "{status}");
    assert_eq!(status["ring_depth"], 1, "{status}");
    assert_eq!(status["ring_error"], Value::Null, "{status}");
    if status["os_sink_active"] == false {
        assert_eq!(status["frames_published"], 0);
        assert!(
            status["status"].as_str().unwrap().contains("unavailable"),
            "{status}"
        );
    } else {
        assert!(status["frames_published"].as_u64().unwrap() > 0);
    }
    assert_eq!(
        client.call("studio_camera", json!({"enabled":false}))["status"],
        "disabled"
    );
    assert!(WindowsVirtualCameraReader::open_named(&mapping).is_err());
    let stopped = client.call("capture_stop", json!({}));
    assert!(stopped["frames"].as_u64().unwrap() > 0);
    client.call("studio_camera", json!({"enabled":true}));
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let status = client.call("studio_status", json!({}));
        assert_eq!(status["capture"]["running"], false);
        let camera = &status["workspace"]["virtual_camera"];
        if camera["os_sink_active"] == true
            || camera["status"].as_str().unwrap().contains("unavailable")
        {
            assert_eq!(
                camera["os_sink_active"] == true,
                camera["frames_published"].as_u64().unwrap() > 0
            );
            break;
        }
        assert!(Instant::now() < deadline, "{camera}");
        thread::sleep(Duration::from_millis(20));
    }
    client.call("studio_camera", json!({"enabled":false}));
}

#[cfg(windows)]
#[test]
fn virtual_camera_source_switches_between_program_preview_and_pinned_scene() {
    let _vcam_guard = VCAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use disc_os_ffi::vcam_win::{probe_windows_virtual_camera, WindowsVirtualCameraReader};
    let mapping = probe_windows_virtual_camera().shared_mapping_name;
    let dir = data("camera-source");
    let server = Server::new(&dir);
    let mut client = server.client();
    client.call("capture_start", json!({"name":"source-check"}));
    client.call(
        "studio_camera",
        json!({"enabled": true, "source": "program"}),
    );

    let wait_color = |client: &mut Socket, expected_bgr: [u8; 3]| {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(reader) = WindowsVirtualCameraReader::open_named(&mapping) {
                if let Some((w, h, _, pixels)) = reader.read_latest() {
                    assert_eq!((w, h), (128, 96));
                    if pixels[..3] == expected_bgr {
                        break;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "Missing virtual camera frame {expected_bgr:?}: {}",
                client.call("studio_status", json!({}))
            );
            thread::sleep(Duration::from_millis(20));
        }
    };

    // Active Program scene is "Front" (red FF0000 -> BGR [0, 0, 255]).
    wait_color(&mut client, [0, 0, 255]);

    // Switching output.virtual_camera_source to "preview" outputs "Side" (blue [255, 0, 0])
    // while Program remains on "Front".
    let preview_status = client.call("studio_camera", json!({"source": "preview"}));
    assert_eq!(preview_status["source"], "preview");
    wait_color(&mut client, [255, 0, 0]);
    assert_eq!(
        client.call("studio_status", json!({}))["scene"]["name"],
        "Front"
    );

    // Explicitly cueing "Front" as the preview scene updates the preview camera feed.
    let cued = client.call(
        "studio_camera",
        json!({"source": "preview", "preview_scene": "Front"}),
    );
    assert_eq!(cued["preview_scene"], "Front");
    wait_color(&mut client, [0, 0, 255]);

    // Pinning output.virtual_camera_source to "scene" ("Front") keeps publishing "Front"
    // even after Program switches to "Side".
    let pinned = client.call(
        "studio_camera",
        json!({"source": "scene", "scene": "Front"}),
    );
    assert_eq!(pinned["source"], "scene");
    assert_eq!(pinned["scene"], "Front");
    client.call(
        "scene_switch",
        json!({"scene": "Side", "transition": "cut"}),
    );
    assert_eq!(
        client.call("studio_status", json!({}))["scene"]["name"],
        "Side"
    );
    wait_color(&mut client, [0, 0, 255]);

    // Switching back to "program" immediately publishes the active "Side" scene (blue).
    client.call("studio_camera", json!({"source": "program"}));
    wait_color(&mut client, [255, 0, 0]);

    // Unknown pinned scene is truthfully rejected.
    assert!(client.request(
        "studio_camera",
        json!({"source": "scene", "scene": "DoesNotExist"})
    )["error"]
        .is_object());

    client.call("studio_camera", json!({"enabled": false}));
    client.call("capture_stop", json!({}));
}

#[test]
fn remote_command_limit_is_configurable_via_cli_settings_and_uncapped_in_yolo() {
    let oversized_pad = " ".repeat(70 * 1024);
    let oversized_payload = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"studio_status\",\"params\":{{{oversized_pad}}}}}"
    );
    assert!(oversized_payload.len() > 64 * 1024);

    // 1. Default 64 KiB limit rejects a > 64 KiB command with WebSocket close code 1009.
    let dir_default = data("remote-cap-default");
    let srv_default = Server::new(&dir_default);
    let mut client_default = srv_default.client();
    let status_default = client_default.call("studio_status", json!({}));
    assert_eq!(status_default["remote"]["max_command_bytes"], 65536);
    assert_eq!(
        status_default["remote"]["effective_max_command_bytes"],
        65536
    );
    assert_eq!(status_default["remote"]["uncapped"], false);
    client_default.send(129, oversized_payload.as_bytes());
    assert_eq!(client_default.read(136), 1009u16.to_be_bytes());
    drop(srv_default);

    // 2. CLI --max-command-bytes raises the limit at runtime so the > 64 KiB command succeeds.
    let dir_raised = data("remote-cap-raised");
    let srv_raised = Server::with_args(&dir_raised, &["--max-command-bytes", "131072"]);
    let mut client_raised = srv_raised.client();
    let status_raised = client_raised.call("studio_status", json!({}));
    assert_eq!(status_raised["remote"]["max_command_bytes"], 131072);
    assert_eq!(
        status_raised["remote"]["effective_max_command_bytes"],
        131072
    );
    assert_eq!(status_raised["remote"]["uncapped"], false);
    client_raised.send(129, oversized_payload.as_bytes());
    let reply: Value = serde_json::from_slice(&client_raised.read(129)).unwrap();
    assert_eq!(reply["id"], 99);
    assert_eq!(reply["result"]["scene"]["name"], "Front");
    drop(srv_raised);

    // 3. YOLO mode lifts the remote command cap automatically even with default setting.
    let dir_yolo = data("remote-cap-yolo");
    let srv_yolo = Server::with_args(&dir_yolo, &["--yolo"]);
    let mut client_yolo = srv_yolo.client();
    let status_yolo = client_yolo.call("studio_status", json!({}));
    assert_eq!(status_yolo["remote"]["uncapped"], true);
    assert!(status_yolo["remote"]["effective_max_command_bytes"].is_null());
    client_yolo.send(129, oversized_payload.as_bytes());
    let reply_yolo: Value = serde_json::from_slice(&client_yolo.read(129)).unwrap();
    assert_eq!(reply_yolo["id"], 99);
    assert_eq!(reply_yolo["result"]["scene"]["name"], "Front");
    drop(srv_yolo);

    // 4. Persisted studio.json setting studio.remote_max_command_bytes = 0 also uncapped.
    let dir_zero = data("remote-cap-zero");
    fs::write(
        dir_zero.join("studio.json"),
        json!({"overrides": {"studio.remote_max_command_bytes": 0}}).to_string(),
    )
    .unwrap();
    let srv_zero = Server::new(&dir_zero);
    let mut client_zero = srv_zero.client();
    let status_zero = client_zero.call("studio_status", json!({}));
    assert_eq!(status_zero["remote"]["max_command_bytes"], 0);
    assert_eq!(status_zero["remote"]["uncapped"], true);
    client_zero.send(129, oversized_payload.as_bytes());
    let reply_zero: Value = serde_json::from_slice(&client_zero.read(129)).unwrap();
    assert_eq!(reply_zero["id"], 99);
    assert_eq!(reply_zero["result"]["scene"]["name"], "Front");
}

#[test]
fn connection_limits_are_local_and_yolo_keeps_all_peers_available() {
    let dir = data("remote-connections");
    let server = Server::with_args(&dir, &["--max-connections=1"]);
    let mut first = server.client();
    let mut refused = BufReader::new(TcpStream::connect(&server.addr).unwrap());
    refused
        .get_ref()
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut line = String::new();
    refused.read_line(&mut line).unwrap();
    assert!(line.starts_with("HTTP/1.1 503"), "{line}");
    let status = first.call("studio_status", json!({}));
    assert_eq!(status["remote"]["effective_max_connections"], 1);
    assert_eq!(status["remote"]["listening"], true);
    drop(server);
    let server = Server::with_args(&dir, &["--max-connections", "1", "--yolo"]);
    let mut clients = (0..26).map(|_| server.client()).collect::<Vec<_>>();
    let status = clients[0].call("studio_status", json!({}));
    assert_eq!(status["remote"]["max_connections"], 1);
    assert!(status["remote"]["effective_max_connections"].is_null());
    assert_eq!(
        clients.last_mut().unwrap().call("studio_status", json!({}))["remote"]["listening"],
        true
    );
}

#[test]
fn fragmented_commands_share_one_budget_and_control_frames_stay_independent() {
    let dir = data("fragmented");
    let server = Server::with_args(&dir, &["--max-command-bytes", "64"]);
    let mut client = server.client();
    client.send(1, br#"{"jsonrpc":"2.0","#);
    client.send(137, &[51; 125]);
    assert_eq!(client.read(138), [51; 125]);
    client.send(128, br#""id":7,"method":"studio_status"}"#);
    let reply: Value = serde_json::from_slice(&client.read(129)).unwrap();
    assert_eq!(reply["result"]["scene"]["name"], "Front");
    client.send(1, &[b' '; 40]);
    client.send(128, &[b' '; 25]);
    assert_eq!(client.read(136), 1009u16.to_be_bytes());
    // The close code and orderly EOF must arrive even if the client sent
    // just a length, or already has several TCP packets in flight.
    for len in [0, 65, 8192, 131072] {
        let mut peer = server.client();
        if len == 0 {
            peer.0
                .get_mut()
                .write_all(&[129, 255, 0, 0, 0, 1, 0, 0, 0, 0])
                .unwrap();
        } else {
            peer.send(129, &vec![b' '; len]);
        }
        assert_eq!(peer.read(136), 1009u16.to_be_bytes());
        assert_eq!(peer.0.read(&mut [0]).unwrap(), 0);
    }
    let mut next = server.client();
    next.send(129, br#"{"jsonrpc":"2.0","id":8,"method":"studio_status"}"#);
    let reply: Value = serde_json::from_slice(&next.read(129)).unwrap();
    assert_eq!(reply["result"]["remote"]["listening"], true);
}

#[test]
fn failed_recorder_start_reports_the_source_error_and_allows_retry() {
    let dir = data("start-failure");
    let file = dir.join("capture-scenes");
    let original = fs::read(&file).unwrap();
    let mut scenes: Value = serde_json::from_slice(&original).unwrap();
    scenes["scenes"][0]["layers"][0]["source"] =
        json!({"kind":"image","id":dir.join("missing.ppm")});
    fs::write(&file, scenes.to_string()).unwrap();
    let server = Server::new(&dir);
    let mut client = server.client();
    let failed = client.request("capture_start", json!({"name":"missing"}));
    assert!(failed["error"].is_object(), "{failed}");
    let status = client.call("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], false);
    assert_eq!(status["remote"]["listening"], true);
    fs::write(&file, original).unwrap();
    assert_eq!(
        client.call("capture_start", json!({"name":"retry"}))["running"],
        true
    );
    let result = client.call("capture_stop", json!({}));
    assert!(result["frames"].as_u64().unwrap() > 0);
}

#[test]
fn failed_camera_configuration_preserves_previous_working_settings() {
    let _vcam_guard = VCAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = data("camera-atomic");
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(dir.join("settings"), settings.join("\n")).unwrap();
    let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
    let (rpc_sock, remote_sock) = (reserve(), reserve());
    let rpc_port = rpc_sock.local_addr().unwrap().port();
    let remote_addr = remote_sock.local_addr().unwrap();
    fs::write(
        dir.join("studio.json"),
        json!({"overrides":{
            "output.replay_buffer_enabled": false,
            "video.fps_num": 15,
            "video.fps_den": 1,
            "studio.remote_enabled": true,
            "studio.remote_port": remote_addr.port()
        }})
        .to_string(),
    )
    .unwrap();
    drop((rpc_sock, remote_sock));

    let mut child = process(&dir)
        .args(["--serve", &rpc_port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut banner = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut banner)
        .unwrap();
    let key = fs::read_to_string(dir.join("server.key"))
        .unwrap()
        .trim()
        .to_owned();
    let server = Server {
        child,
        addr: remote_addr.to_string(),
        key: key.clone(),
    };
    let mut ws = server.client();

    let mcp_rpc = |method: &str, params: Value| -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", rpc_port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{rpc_port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let payload = raw.split_once("\r\n\r\n").expect("HTTP body").1;
        serde_json::from_str(payload).unwrap_or_else(|e| panic!("bad MCP JSON: {e}: {raw}"))
    };

    let read_disk_overrides = || -> Value {
        let doc: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("studio.json")).unwrap()).unwrap();
        doc["overrides"].clone()
    };

    // Establish a working virtual camera configuration pinned to "Front" with preview cued to "Front".
    ws.call("capture_start", json!({"name": "camera-atomic"}));
    let working = ws.call(
        "studio_camera",
        json!({
            "enabled": true,
            "source": "scene",
            "scene": "Front",
            "preview_scene": "Front"
        }),
    );
    assert_eq!(working["enabled"], true);
    assert_eq!(working["source"], "scene");
    assert_eq!(working["scene"], "Front");
    assert_eq!(working["preview_scene"], "Front");

    #[cfg(windows)]
    {
        use disc_os_ffi::vcam_win::{probe_windows_virtual_camera, WindowsVirtualCameraReader};
        let mapping = probe_windows_virtual_camera().shared_mapping_name;
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(reader) = WindowsVirtualCameraReader::open_named(&mapping) {
                if let Some((w, h, _, pixels)) = reader.read_latest() {
                    if (w, h) == (128, 96) && pixels[..3] == [0, 0, 255] {
                        break;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "Expected Front red frame over virtual camera IPC"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    // A one-shot ring write must not claim delivery through the live device
    // or displace Studio's pinned feed.
    #[cfg(windows)]
    {
        let reply = mcp_rpc(
            "tools/call",
            json!({
                "name":"streaming_outputs",
                "arguments":{"action":"vcam","publish":true,"width":64,"height":48}
            }),
        );
        let picture = &reply["result"]["structuredContent"];
        assert_eq!(picture["accepted"], true, "{reply}");
        assert_eq!(picture["source"], "live_studio_program");
        assert_eq!(picture["os_sink_active"], false);
        assert_eq!(picture["sink_kind"], "studio_ring");
        assert!(picture["sink_status"]
            .as_str()
            .unwrap()
            .contains("Studio owns"));
        assert_eq!(ws.call("studio_camera", json!({}))["scene"], "Front");
    }

    // 1. Multi-field studio_camera request with an invalid pinned scene must fail atomically:
    // neither preview_scene, source, nor scene may be mutated or persisted.
    let bad_multi = ws.request(
        "studio_camera",
        json!({
            "preview_scene": "Side",
            "source": "scene",
            "scene": "DoesNotExist"
        }),
    );
    assert!(bad_multi["error"].is_object(), "{bad_multi}");
    let after_multi = ws.call("studio_camera", json!({}));
    assert_eq!(after_multi["enabled"], true);
    assert_eq!(after_multi["source"], "scene");
    assert_eq!(after_multi["scene"], "Front");
    assert_eq!(after_multi["preview_scene"], "Front");
    let disk_after_multi = read_disk_overrides();
    assert_eq!(disk_after_multi["output.virtual_camera_enabled"], true);
    assert_eq!(disk_after_multi["output.virtual_camera_source"], "scene");
    assert_eq!(disk_after_multi["output.virtual_camera_scene"], "Front");

    // 2. Multi-field studio_camera request with valid scene + invalid source must not persist scene.
    let bad_source = ws.request(
        "studio_camera",
        json!({"scene": "Side", "source": "invalid_bus"}),
    );
    assert!(bad_source["error"].is_object(), "{bad_source}");
    let disk_after_source = read_disk_overrides();
    assert_eq!(disk_after_source["output.virtual_camera_source"], "scene");
    assert_eq!(disk_after_source["output.virtual_camera_scene"], "Front");

    // 3. MCP tools/call settings_set with an invalid pinned scene while enabled on "scene"
    // must fail without persisting the invalid scene name.
    let bad_settings_set = mcp_rpc(
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": {"key": "output.virtual_camera_scene", "value": "DoesNotExist"}
        }),
    );
    assert_eq!(
        bad_settings_set["result"]["isError"], true,
        "{bad_settings_set}"
    );
    let disk_after_settings_set = read_disk_overrides();
    assert_eq!(
        disk_after_settings_set["output.virtual_camera_scene"],
        "Front"
    );

    // 4. Switch to "program", store a nonexistent scene name while inactive, then attempt
    // switching source to "scene" via both settings_set and dotted settings.set — both must
    // fail and leave source = "program" persisted on disk and live.
    let prog = ws.call("studio_camera", json!({"source": "program"}));
    assert_eq!(prog["source"], "program");
    let set_inactive_scene = mcp_rpc(
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": {"key": "output.virtual_camera_scene", "value": "DoesNotExist"}
        }),
    );
    assert_eq!(
        set_inactive_scene["result"]["isError"], false,
        "{set_inactive_scene}"
    );
    let bad_switch_mcp = mcp_rpc(
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": {"key": "output.virtual_camera_source", "value": "scene"}
        }),
    );
    assert_eq!(
        bad_switch_mcp["result"]["isError"], true,
        "{bad_switch_mcp}"
    );
    assert_eq!(
        read_disk_overrides()["output.virtual_camera_source"],
        "program"
    );

    let bad_switch_dotted = mcp_rpc(
        "settings.set",
        json!({"key": "output.virtual_camera_source", "value": "scene"}),
    );
    assert!(
        bad_switch_dotted["error"].is_object(),
        "{bad_switch_dotted}"
    );
    assert_eq!(
        read_disk_overrides()["output.virtual_camera_source"],
        "program"
    );
    assert_eq!(ws.call("studio_camera", json!({}))["source"], "program");

    // 5. Disable camera, configure invalid source+scene while disabled, then verify enabling
    // fails atomically across studio_camera, MCP settings_set, and CLI --settings-set.
    ws.call("studio_camera", json!({"enabled": false}));
    ws.call(
        "studio_camera",
        json!({"source": "scene", "scene": "DoesNotExist"}),
    );
    assert!(ws.request("studio_camera", json!({"enabled": true}))["error"].is_object());
    assert_eq!(
        read_disk_overrides()["output.virtual_camera_enabled"],
        false
    );

    let bad_enable_mcp = mcp_rpc(
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": {"key": "output.virtual_camera_enabled", "value": true}
        }),
    );
    assert_eq!(
        bad_enable_mcp["result"]["isError"], true,
        "{bad_enable_mcp}"
    );
    assert_eq!(
        read_disk_overrides()["output.virtual_camera_enabled"],
        false
    );

    let cli_enable = process(&dir)
        .args(["--settings-set", "output.virtual_camera_enabled=true"])
        .output()
        .unwrap();
    assert!(
        !cli_enable.status.success(),
        "CLI --settings-set must reject enabling virtual camera on missing scene"
    );
    assert_eq!(
        read_disk_overrides()["output.virtual_camera_enabled"],
        false
    );

    // 6. A complete valid multi-field studio_camera request replacing the bad scene succeeds
    // atomically even when the previously persisted inactive scene was invalid.
    let recovered = ws.call(
        "studio_camera",
        json!({"enabled": true, "source": "scene", "scene": "Side"}),
    );
    assert_eq!(recovered["enabled"], true);
    assert_eq!(recovered["source"], "scene");
    assert_eq!(recovered["scene"], "Side");
    let disk_recovered = read_disk_overrides();
    assert_eq!(disk_recovered["output.virtual_camera_enabled"], true);
    assert_eq!(disk_recovered["output.virtual_camera_source"], "scene");
    assert_eq!(disk_recovered["output.virtual_camera_scene"], "Side");

    ws.call("studio_camera", json!({"enabled": false}));
    ws.call("capture_stop", json!({}));
}
