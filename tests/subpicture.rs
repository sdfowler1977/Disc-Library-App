use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn scratch() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
    fs::create_dir_all(&root).unwrap();
    let dir = root.join(format!(
        "dvd-subpicture-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    dir
}

fn inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let mut packet = vec![
        0, 0, 0, 4, 0, 0x5a, 0, 0, 0, 1, 2, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0,
        0x1e, 0, 0x21, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
    ];
    let len = packet.len() as u16;
    packet[..2].copy_from_slice(&len.to_be_bytes());
    let spu = dir.join("menu.spu");
    let clut = dir.join("palette.clut");
    fs::write(&spu, packet).unwrap();
    let mut colors = [0u8; 48];
    colors[42..45].copy_from_slice(&[255, 128, 128]);
    fs::write(&clut, colors).unwrap();
    (spu, clut)
}

fn assert_png(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[16..24], &[0, 0, 0, 4, 0, 0, 0, 2]);
    assert_eq!(bytes[25], 6);
    let idat = bytes.windows(4).position(|w| w == b"IDAT").unwrap();
    assert_eq!(
        &bytes[idat + 11..idat + 28],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255]
    );
}

fn binary(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", dir);
    cmd
}

#[test]
fn cli_writes_png_and_refuses_clobber() {
    let dir = scratch();
    let (spu, clut) = inputs(&dir);
    let out = dir.join("menu.png");
    let run = || {
        binary(&dir)
            .args(["--dvd-nav", "--subpicture"])
            .arg(&spu)
            .arg(&clut)
            .arg(&out)
            .output()
            .unwrap()
    };
    let first = run();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&first.stdout).trim(),
        out.display().to_string()
    );
    assert_png(&out);
    assert!(!run().status.success());
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn rpc_writes_png() {
    let dir = scratch();
    let (spu, clut) = inputs(&dir);
    let out = dir.join("served.png");
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        binary(&dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    assert_eq!(endpoint.trim(), format!("http://127.0.0.1:{port}/mcp"));
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    let body = json!({"jsonrpc":"2.0","id":1,"method":"dvd_nav","params":{"packet":spu,"palette":clut,"output":out}}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}", key.trim(), body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let envelope: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(envelope.get("error").is_none(), "{envelope}");
    assert_eq!(envelope["result"]["path"], out.display().to_string());
    assert_png(&out);
}
