//! Binary DVD playback through the command and local RPC entrypoints.
#[path = "../src/disc_optical/ifo.rs"]
mod ifo;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bloat/tmp/dvd-entry-{stamp}"));
    fs::create_dir_all(&path).unwrap();
    path
}
fn sector(id: u8, payload: &[u8]) -> [u8; 2048] {
    let mut out = [0xff; 2048];
    out[..14].copy_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0]);
    out[14..18].copy_from_slice(&[0, 0, 1, id]);
    let size = payload.len() + 8;
    out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
    out[20..28].copy_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1]);
    out[28..28 + payload.len()].copy_from_slice(payload);
    let at = 20 + size;
    out[at..at + 4].copy_from_slice(&[0, 0, 1, 0xbe]);
    out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
    out
}
fn disc(root: &Path) {
    let folder = root.join("VIDEO_TS");
    fs::create_dir_all(&folder).unwrap();
    let video = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        frame_count: 2,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        telecined: false,
        letterboxed: false,
        luma_level: 60,
    });
    let mut sectors = Vec::new();
    for chunk in video.chunks(1900) {
        sectors.extend_from_slice(&sector(0xe0, chunk));
    }
    let mut spu = vec![
        0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0, 28, 0, 31,
        0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
    ];
    let size = spu.len() as u16;
    spu[..2].copy_from_slice(&size.to_be_bytes());
    let mut private = vec![0x20];
    private.extend(spu);
    sectors.extend_from_slice(&sector(0xbd, &private));
    let count = (sectors.len() / 2048) as u32;
    let spec = ifo::VtsSpec {
        vts_number: 1,
        aspect: ifo::AspectRatio::Ratio4x3,
        angles: 1,
        audio_tracks: vec![],
        pgcs: vec![ifo::PgcSpec {
            chapters: 1,
            cells: vec![ifo::CellSpec {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector: count - 1,
                duration_secs: 1,
            }],
            vm_commands: vec![],
        }],
    };
    fs::write(
        folder.join("VIDEO_TS.IFO"),
        ifo::build_vmg_ifo(std::slice::from_ref(&spec), &[]),
    )
    .unwrap();
    fs::write(folder.join("VTS_01_0.IFO"), ifo::build_vts_ifo(&spec)).unwrap();
    fs::write(folder.join("VTS_01_1.VOB"), sectors).unwrap();
}
fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}
fn probe(path: &Path) {
    let output = Command::new(binary())
        .arg("--probe")
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "MP4 playback probe: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(fs::metadata(path).unwrap().len() > 100);
}
fn filtered_readback(source: &Path, output: &Path) -> Vec<u8> {
    let result = Command::new(binary())
        .arg("--video-filters")
        .arg(json!({"source":source,"output":output}).to_string())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "MP4 decode: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let receipt: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(receipt["frames"], 2, "decoded frame count: {receipt}");
    assert_eq!(receipt["width"], 64, "decoded width: {receipt}");
    assert_eq!(receipt["height"], 48, "decoded height: {receipt}");
    probe(output);
    fs::read(output).unwrap()
}
#[test]
fn command_and_serve_play_disc_with_explicit_subtitle_selection() {
    let root = workspace();
    disc(&root);
    let data = root.join("data");
    fs::create_dir_all(&data).unwrap();
    let plain = root.join("plain.mp4");
    let command = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .arg("--dvd-nav")
        .arg(json!({"action":"play","source":root,"output":plain,"title":1}).to_string())
        .output()
        .unwrap();
    assert!(
        command.status.success(),
        "DVD command: {}",
        String::from_utf8_lossy(&command.stderr)
    );
    let result: Value = serde_json::from_slice(&command.stdout).unwrap();
    assert_eq!(result["subtitle_cues"], 0);
    probe(&plain);
    let plain_frames = filtered_readback(&plain, &root.join("plain-readback.mp4"));

    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
    struct ServerGuard {
        child: std::process::Child,
        stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
    }
    impl Drop for ServerGuard {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(drain) = self.stderr_drain.take() {
                let _ = drain.join();
            }
        }
    }
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new(binary())
        .arg("--serve")
        .arg(port.to_string())
        .env("DISC_LIBRARY_DATA", &data)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr_drain = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut drained = Vec::new();
            let _ = pipe.read_to_end(&mut drained);
            drained
        })
    });
    let mut server = ServerGuard {
        child,
        stderr_drain,
    };
    let mut address = String::new();
    BufReader::new(server.child.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    assert!(address.starts_with("http://127.0.0.1:"));
    let key = fs::read_to_string(data.join("server.key")).unwrap();
    let subtitle = root.join("subtitle.mp4");
    let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
        "name":"dvd_nav","arguments":{"action":"play","source":root,"output":subtitle,"title":1,"subtitle":0}}}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{request}",key.trim(),request.len()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let split = response.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let reply: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
    assert!(reply.get("error").is_none(), "RPC failed: {reply}");
    assert_eq!(
        reply["result"]["structuredContent"]["subtitle_cues"], 1,
        "RPC result: {reply}"
    );
    probe(&subtitle);
    assert_ne!(fs::read(&plain).unwrap(), fs::read(&subtitle).unwrap());
    let subtitle_frames = filtered_readback(&subtitle, &root.join("subtitle-readback.mp4"));
    assert_ne!(
        plain_frames, subtitle_frames,
        "decoded subtitle frames must differ from default-off playback"
    );
    drop(server);
}
