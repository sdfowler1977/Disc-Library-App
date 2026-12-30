//! A private, in-process desktop for exercising the OS wire path. It exposes
//! the decoded movie on a root drawable. No host display is opened.
use super::{decode, Case, FLAG};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{Read, Write},
    os::unix::{
        io::AsRawFd,
        net::{UnixListener, UnixStream},
    },
    sync::{Arc, Mutex},
    thread,
};

fn pair(bytes: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

struct Screen {
    frames: Vec<Vec<u8>>,
    reads: Mutex<Vec<(usize, usize)>>,
}

fn client(mut stream: UnixStream, screen: &Screen) {
    let mut handshake = [0; 12];
    if stream.read_exact(&mut handshake).is_err() {
        return;
    }
    let auth = pair(&handshake, 6).next_multiple_of(4) + pair(&handshake, 8).next_multiple_of(4);
    stream.read_exact(&mut vec![0; auth]).unwrap();
    let mut setup = [0u8; 72];
    setup[4..8].copy_from_slice(&0x100000u32.to_le_bytes());
    setup[8..12].copy_from_slice(&0xfffffu32.to_le_bytes());
    setup[20] = 1; // one screen
    setup[32] = 2; // root window
    setup[52] = 160;
    setup[54] = 80;
    setup[70] = 24;
    stream.write_all(&[1, 0, 11, 0, 0, 0, 18, 0]).unwrap();
    stream.write_all(&setup).unwrap();
    let mut serial = 0u16;
    let mut header = [0; 4];
    while stream.read_exact(&mut header).is_ok() {
        serial = serial.wrapping_add(1);
        let mut body = vec![0; pair(&header, 2) * 4 - 4];
        stream.read_exact(&mut body).unwrap();
        let mut reply = [0u8; 32];
        reply[0] = 1;
        reply[2..4].copy_from_slice(&serial.to_le_bytes());
        let mut payload = Vec::new();
        match header[0] {
            55 => continue,         // CreateGC
            3 | 16 | 98 | 101 => {} // attributes, atom, extensions, key map
            14 => {
                reply[1] = 24;
                reply[16] = 160;
                reply[18] = 80;
            }
            38 => {
                let (x, y, buttons) = match screen.reads.lock().unwrap().len() {
                    0 => (0, 0, 0),
                    1 => (100, 40, 1),
                    _ => (159, 79, 0),
                };
                reply[1] = 1;
                reply[16] = x;
                reply[18] = y;
                reply[25] = buttons;
            }
            73 => {
                let (x, y, w, h) = (
                    pair(&body, 4),
                    pair(&body, 6),
                    pair(&body, 8),
                    pair(&body, 10),
                );
                assert_eq!((w, h), (32, 32));
                assert!(x + w <= 160 && y + h <= 80);
                let mut reads = screen.reads.lock().unwrap();
                let frame = &screen.frames[reads.len() % screen.frames.len()];
                for row in y..y + h {
                    for &v in &frame[row * 160 + x..row * 160 + x + w] {
                        payload.extend_from_slice(&[v, v, v, 255]);
                    }
                }
                reads.push((x, y));
                reply[1] = 24;
                reply[4..8].copy_from_slice(&((payload.len() / 4) as u32).to_le_bytes());
            }
            _ => {
                reply[0] = 0;
                reply[1] = 1;
            }
        }
        if stream
            .write_all(&reply)
            .and_then(|_| stream.write_all(&payload))
            .is_err()
        {
            return;
        }
    }
}

#[test]
fn cursor_follow_capture_live_records_os_regions_and_scopes_missing_display() {
    let case = Case::new("display");
    let screen = Arc::new(Screen {
        frames: decode(&case.path("screen.mp4")),
        reads: Mutex::default(),
    });
    let desktop = screen.clone();
    // Short socket address, even for a deep checkout.
    let dir = File::open(&case.0).unwrap();
    let socket = format!("/proc/self/fd/{}/display", dir.as_raw_fd());
    let listener = UnixListener::bind(&socket).unwrap();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let server = thread::spawn(move || {
        thread::scope(|scope| {
            for stream in listener.incoming() {
                if stop_rx.try_recv().is_ok() {
                    break;
                }
                let stream = stream.unwrap();
                let screen = &desktop;
                scope.spawn(move || client(stream, screen));
            }
        });
    });
    let movie = case.path("recording.mp4");
    let args = json!({"output":movie,"width":32,"height":32,"fps":10,"poll_ms":2,
        "duration_ms":1100,"smoothing_ms":0,"cursor":false,"click_highlights":false,"workers":2});
    let result = case
        .command()
        .env("DISPLAY", case.path("display"))
        .env("XAUTHORITY", case.path("noauth"))
        .args([FLAG, "record", &args.to_string()])
        .output()
        .unwrap();
    stop_tx.send(()).unwrap();
    let _ = UnixStream::connect(&socket);
    server.join().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let reads = screen.reads.lock().unwrap();
    assert_eq!(reads[0], (0, 0));
    assert!(reads.contains(&(84, 24)), "{reads:?}");
    assert_eq!(reads.last(), Some(&(128, 48)));
    assert_eq!(report["clicks"], 1);
    assert_eq!(report["duration_ms"], 1100.0);
    let decoded = decode(&movie);
    assert_eq!(decoded.len(), reads.len());
    for (i, &(x, y)) in reads.iter().enumerate() {
        let luma = screen.frames[i % screen.frames.len()][160 * y + x];
        let expected = (16.0 + 219.0 * f64::from(luma) / 255.0).round() as u8;
        assert_eq!(decoded[i][0], expected);
    }
    let original = fs::read(&movie).unwrap();
    let failure = case
        .command()
        .args([
            FLAG,
            "record",
            &json!({"output":movie,"overwrite":true}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!failure.status.success());
    assert_eq!(fs::read(&movie).unwrap(), original);
}
