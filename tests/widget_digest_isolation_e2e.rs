use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn missing_widget_digest_does_not_disable_public_entries() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("widget-digest-{}-{stamp}", std::process::id()));
    let widgets = root.join("design/widgets");
    let data = root.join("data");
    copy_tree(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("design"),
        &root.join("design"),
    );
    fs::create_dir_all(&data).unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.capture-studio.dzv3");
    let mut document: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
    document.as_object_mut().unwrap().remove("content_digest");
    fs::write(
        widgets.join("widget.disc-library.capture-studio.dzv3"),
        document.to_string(),
    )
    .unwrap();

    let run = |args: &[&str]| {
        Command::new(BIN)
            .args(args)
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .unwrap()
    };
    let settings = run(&["--settings-describe"]);
    assert!(
        settings.status.success(),
        "settings: {}",
        String::from_utf8_lossy(&settings.stderr)
    );

    // A small current media input drives the comparison engine through the CLI.
    let first = root.join("first.bmp");
    let second = root.join("second.bmp");
    let output = root.join("comparison.png");
    let mut bmp = vec![0u8; 58];
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&58u32.to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&1u32.to_le_bytes());
    bmp[22..26].copy_from_slice(&1u32.to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp[54..57].copy_from_slice(&[30, 20, 10]);
    fs::write(&first, &bmp).unwrap();
    bmp[54] = 40;
    fs::write(&second, &bmp).unwrap();
    let request = json!({"source": first, "second": second, "output": output, "mode":"difference"});
    let comparison = run(&["--ab-compare", &request.to_string()]);
    assert!(
        comparison.status.success(),
        "comparison: {}",
        String::from_utf8_lossy(&comparison.stderr)
    );
    assert!(output.exists());

    // UI rendering requires a display; the same test runs under the suite's
    // software display and also remains useful on a headless host.
    if std::env::var_os("DISPLAY").is_some() {
        let snapshot = root.join("operations.png");
        let ui = run(&["--snapshot", snapshot.to_str().unwrap(), "operations"]);
        assert!(
            ui.status.success(),
            "UI: {}",
            String::from_utf8_lossy(&ui.stderr)
        );
        assert!(snapshot.exists());
    }

    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut child = Server(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut address = String::new();
    BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "server: {address}"
    );
    let key = fs::read_to_string(data.join("server.key")).unwrap();
    let rpc = |id: u32, name: &str, args: Value| {
        let payload = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}", key.trim(), payload.len()).unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();
        let offset = bytes
            .windows(4)
            .position(|part| part == b"\r\n\r\n")
            .unwrap()
            + 4;
        serde_json::from_slice::<Value>(&bytes[offset..]).unwrap()
    };
    let failed = rpc(
        1,
        "ab_compare",
        json!({"source":"/missing.bmp","second":"/missing.bmp","output":root.join("bad.png")}),
    );
    assert!(
        failed["result"]["isError"] == true || failed.get("error").is_some(),
        "{failed}"
    );
    let mut server_request = request;
    server_request["output"] = json!(root.join("server.png"));
    let healthy = rpc(2, "ab_compare", server_request);
    assert!(
        healthy.get("error").is_none(),
        "server did not recover: {healthy}"
    );
    assert!(root.join("server.png").exists());
    drop(child);
    let _ = fs::remove_dir_all(root);
}
