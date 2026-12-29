use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    time::Duration,
};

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

struct Server(Child);
fn wait_receiver_ready(address: std::net::SocketAddr) {
    for _ in 0..150 {
        if std::net::UdpSocket::bind(address).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("stream receiver did not bind {address}");
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn served_capture_saves_playable_replay() {
    let root = std::path::PathBuf::from(format!(
        "bloat/tmp/served-replay-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let address = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let phrase = "local program connection";
    let mut receiver = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
        .args([
            "--transport-srt",
            "live-receive",
            &json!({"role":"listener","bind":address.to_string(),"count":2,"timeout_ms":30000})
                .to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    wait_receiver_ready(address);
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env(
                "DISC_CAPTURE_STREAM",
                format!("srt://{address}?mode=caller"),
            )
            .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
            .env("DISC_LIBRARY_DATA", &root)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"));
    let key = fs::read_to_string(root.join("server.key")).unwrap();
    let call = |name: &str, arguments: Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(socket, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(), body.len(), body).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };
    let connection = root.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{}\n", key.trim())).unwrap();
    let shortcut = |kind: &str| {
        let bindings = json!({"stroke":"Ctrl+M","bindings":{"Ctrl+M":{"kind":kind}}});
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &root)
            .arg("--studio")
            .arg(&connection)
            .args(["hotkey_macros", &bindings.to_string()])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let value: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(value["actions_run"], 1);
    };
    shortcut("toggle_source_mute");
    assert_eq!(
        call("studio_status", json!({}))["structuredContent"]["audio_tracks"][0]["muted"],
        true
    );
    shortcut("toggle_source_mute");
    assert_eq!(
        call(
            "scene_new",
            json!({"name":"Backdrop","width":32,"height":32})
        )["isError"],
        false
    );
    assert_eq!(
        call(
            "source_switch",
            json!({"kind":"color","id":"color","layer":"Foreground"})
        )["isError"],
        false
    );
    assert_eq!(
        call("capture_start", json!({"name":"capture"}))["isError"],
        false
    );
    let stream = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        stream.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    let streamed: Value = serde_json::from_slice(&stream.stdout).unwrap();
    let packets = streamed["packets"].as_array().unwrap();
    assert!(packets.iter().any(
        |packet| packet["kind"] == 0 && !packet["payload_base64"].as_str().unwrap().is_empty()
    ));
    assert!(packets.iter().any(
        |packet| packet["kind"] == 1 && !packet["payload_base64"].as_str().unwrap().is_empty()
    ));
    std::thread::sleep(Duration::from_millis(300));
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "{stopped}");
    let saved = call("replay_save", json!({"duration_seconds":2,"name":"replay"}));
    assert_eq!(saved["isError"], false, "{saved}");
    let receipt = &saved["structuredContent"];
    assert!(receipt["video_packet_count"].as_u64().unwrap_or(0) > 0);
    let path = receipt["saved"].as_str().unwrap();
    let decoded = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .args([
            "--video-filters",
            &json!({"source":path,"output":root.join("decoded.mp4")}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let verified: Value = serde_json::from_slice(&decoded.stdout).unwrap();
    assert_eq!(verified["frames"], receipt["video_packet_count"]);
    assert_eq!(verified["frames"], stopped["structuredContent"]["frames"]);
    let bytes = fs::read(path).unwrap();
    assert!(bytes.windows(4).any(|part| part == b"ftyp"));
    assert!(bytes.windows(4).any(|part| part == b"mdat"));
    assert!(bytes.windows(4).any(|part| part == b"moov"));
    let address = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let mut receiver = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
        .args([
            "--transport-srt",
            "live-receive",
            &json!({"role":"listener","bind":address.to_string(),"count":2,"timeout_ms":30000})
                .to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    wait_receiver_ready(address);
    let endpoint = format!("srt://{address}?mode=caller");
    let toggle = json!({"stroke":"Ctrl+S","endpoint":endpoint,"bindings":{"Ctrl+S":{"kind":"toggle_streaming"}}});
    let started = call("hotkey_macros", toggle.clone());
    assert_eq!(started["isError"], false, "{started}");
    assert_eq!(started["structuredContent"]["results"][0]["running"], true);
    assert!(
        started.to_string().find(&endpoint).is_none(),
        "endpoint is private"
    );
    assert_eq!(
        call("studio_status", json!({}))["structuredContent"]["stream"]["running"],
        true
    );
    let streamed = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        streamed.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    let received: Value = serde_json::from_slice(&streamed.stdout).unwrap();
    assert!(received["packets"]
        .as_array()
        .is_some_and(|packets| !packets.is_empty()));
    let stopped = call("hotkey_macros", toggle);
    assert_eq!(stopped["isError"], false, "{stopped}");
    assert_eq!(stopped["structuredContent"]["results"][0]["running"], false);
    assert_eq!(
        call("studio_status", json!({}))["structuredContent"]["stream"]["running"],
        false
    );
}
