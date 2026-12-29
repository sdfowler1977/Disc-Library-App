//! End-to-end verification of the `video_capture_device` operation on real
//! media: a live capture device enumerated through the CLI with its formats and
//! frame sizes, a resolution / frame rate / pixel format / input selection
//! configured and persisted to the settings registry, the camera controls a
//! device exposes reported, the scoped unavailability message, and a live
//! recording that moves device frames into a container file over the `--serve`
//! RPC surface.
//!
//! One physical capture device is shared by every device-dependent test, so the
//! tests hold a process-wide lock and never overlap. A v4l2loopback device only
//! reports frame sizes and only streams while a writer is attached, so the
//! tests that configure or record attach an in-house writer for their duration
//! and drop it afterwards. A real UVC webcam or HDMI/USB capture card needs no
//! writer; the attach is best-effort and simply writes into the card.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// Every device-dependent test touches the single physical capture device, so a
/// configure never lands in the middle of another test's recording.
static DEVICE: Mutex<()> = Mutex::new(());

fn device_lock() -> MutexGuard<'static, ()> {
    DEVICE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The shared writer is attached once for the whole test binary and lives until
/// the process exits; re-attaching per test would thrash the device format.
static WRITER: OnceLock<Mutex<Option<JoinHandle<()>>>> = OnceLock::new();

struct Work(PathBuf);

impl Work {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "dl-vcam-e2e-{}-{stamp}-{tag}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(dir.join("settings"), settings.join("\n")).unwrap();
        Self(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn cmd(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.current_dir(&self.0).env("DISC_LIBRARY_DATA", &self.0);
        command
    }

    /// Run one video_capture_device operation through the CLI surface.
    fn vcam(&self, input: Value) -> Value {
        let out = self
            .cmd()
            .args(["--video_capture_device", &input.to_string()])
            .output()
            .expect("the CLI runs");
        serde_json::from_slice(&out.stdout).unwrap_or_else(|error| {
            panic!(
                "the CLI reply is not valid JSON ({error}):\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        })
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A live `--serve` MCP endpoint speaking the same operation surface the GUI
/// and remote clients use, so the recording is driven exactly as shipped.
struct McpServer {
    child: Child,
    addr: String,
    key: String,
}

impl McpServer {
    fn start(work: &Work) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .cmd()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(line.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(work.file("server.key")).unwrap();
        Self { child, addr, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            self.addr,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn call_ok(&self, name: &str, args: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        assert!(reply.get("error").is_none(), "{name}: {reply}");
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The first enumerated capture device, or None when the host carries none.
fn first_device(work: &Work) -> Option<Value> {
    let report = work.vcam(json!({"action": "list"}));
    if report["available"] != json!(true) {
        return None;
    }
    let device = report["devices"][0].clone();
    if device.is_null() {
        return None;
    }
    Some(device)
}

/// The first frame size the attached device delivers, with the format name that
/// carries it. A loopback device reports the writer's locked format; a real
/// capture card reports its own list.
fn deliverable_selection(work: &Work, path: &str) -> (u64, u64, String) {
    let listed = work.vcam(json!({"action": "list"}));
    let device = listed["devices"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d[if cfg!(windows) { "name" } else { "path" }].as_str() == Some(path))
        .expect("the attached device is listed");
    for format in device["formats"].as_array().unwrap() {
        if let Some(size) = format["sizes"].as_array().and_then(|sizes| {
            sizes
                .iter()
                .min_by_key(|s| s["width"].as_u64().unwrap() * s["height"].as_u64().unwrap())
        }) {
            return (
                size["width"].as_u64().unwrap(),
                size["height"].as_u64().unwrap(),
                format["name"].as_str().unwrap_or("yuyv").to_owned(),
            );
        }
    }
    (640, 480, "yuyv".to_owned())
}

/// Attach an in-house writer so a v4l2loopback device has a live source: it
/// then reports a concrete frame size and streams on demand. Attached once for
/// the whole binary; a real capture card ignores it. Returns the device path used.
///
/// The writer drives 256x256 packed BGRA because that picture is exactly
/// 262144 bytes, the chunk size the writer's stream layer cuts at: every write
/// then lands as one whole frame and the loopback device reports it complete. A
/// larger picture makes the device forward the writer's buffer chunks as short
/// frames instead, which the product pads — the module's unit tests cover that
/// path. The writer locks the device format through the product's own V4L2
/// output writer before the first picture goes out, and paces itself to the
/// frame rate instead of burning a core.
fn ensure_writer(device: &Value) -> String {
    if cfg!(windows) {
        return device["name"].as_str().unwrap().to_owned();
    }
    let path = device["path"]
        .as_str()
        .expect("a device names a path")
        .to_owned();
    let cell = WRITER.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.is_none() {
        match spawn_loopback_writer(&path) {
            Ok(handle) => *guard = Some(handle),
            Err(error) => eprintln!("no in-house writer attached ({error}); a real capture card still streams"),
        }
        // Give the writer time to attach and lock the device format before the
        // operation enumerates or streams.
        thread::sleep(Duration::from_millis(1500));
    }
    path
}

/// Spawn the writer thread that feeds the loopback device. The thread lives
/// until the process exits; a host without a V4L2 video output driver simply
/// reports no writer and the tests fall through to a real capture card.
fn spawn_loopback_writer(path: &str) -> std::io::Result<JoinHandle<()>> {
    #[cfg(target_os = "linux")]
    {
        let device = path.to_owned();
        thread::Builder::new()
            .name("loopback-writer".to_owned())
            .spawn(move || {
                if let Err(error) = drive_loopback_source(&device) {
                    eprintln!(
                        "the in-house loopback writer stopped ({error}); a real capture card still streams"
                    );
                }
            })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no V4L2 video output driver on this platform",
        ))
    }
}

/// Drive one loopback device: lock its format through the product's own V4L2
/// output writer, then push a whole 262144-byte picture every 33 ms so the
/// device reports a concrete frame size and streams on demand.
#[cfg(target_os = "linux")]
fn drive_loopback_source(path: &str) -> Result<(), String> {
    use std::time::Instant;
    // 256x256 packed BGRA is exactly 262144 bytes, so every write lands as one
    // whole frame instead of a short chunk.
    let width = 256u32;
    let height = 256u32;
    let mut file = disc_os_ffi::camera_output::open(std::path::Path::new(path), width, height)?;
    let mut picture = vec![0u8; (width as usize) * (height as usize) * 4];
    let interval = Duration::from_millis(1000 / 30);
    let mut next = Instant::now() + interval;
    let mut index = 0u64;
    loop {
        paint_loopback_picture(&mut picture, index);
        let mut offset = 0usize;
        while offset < picture.len() {
            match file.write(&picture[offset..]) {
                Ok(0) => return Err("the loopback device accepted no picture bytes".to_owned()),
                Ok(count) => offset += count,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    // The device buffer is full: hold the picture and retry
                    // until a reader drains it.
                    thread::sleep(Duration::from_millis(2));
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        index = index.wrapping_add(1);
        let now = Instant::now();
        if next > now {
            thread::sleep(next - now);
        }
        // Resynchronise after a stall instead of bursting the backlog out.
        next = std::cmp::max(next + interval, now + interval);
    }
}

/// Paint one test pattern picture: studio-range colour bars over a luma ramp
/// with a moving window, so every frame the device delivers differs. The bars
/// sit in packed BGRA order — [B, G, R, X] in memory — which the product's own
/// reader accepts.
#[cfg(target_os = "linux")]
fn paint_loopback_picture(picture: &mut [u8], index: u64) {
    const WIDTH: usize = 256;
    const HEIGHT: usize = 256;
    debug_assert_eq!(picture.len(), WIDTH * HEIGHT * 4);
    const BARS: [[u8; 3]; 8] = [
        [235, 235, 235], // white
        [16, 235, 235],  // yellow
        [235, 235, 16],  // cyan
        [16, 235, 16],   // green
        [235, 16, 235],  // magenta
        [16, 16, 235],   // red
        [235, 16, 16],   // blue
        [16, 16, 16],    // black
    ];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let offset = (row * WIDTH + column) * 4;
            let pixel = if row < HEIGHT / 2 {
                BARS[column * BARS.len() / WIDTH]
            } else {
                let ramp = 16 + (column * 219 / WIDTH) as u8;
                let window_row = row - HEIGHT / 2;
                let moving = window_row >= 32
                    && window_row < 96
                    && (column + index as usize / 4) % WIDTH < 48;
                if moving {
                    [250, 250, 250]
                } else {
                    [ramp, ramp, ramp]
                }
            };
            picture[offset] = pixel[0];
            picture[offset + 1] = pixel[1];
            picture[offset + 2] = pixel[2];
            picture[offset + 3] = 255;
        }
    }
}

#[test]
fn the_cli_lists_a_device_with_formats_or_reports_unavailable() {
    let work = Work::new("list");
    let _lock = device_lock();
    let report = work.vcam(json!({"action": "list"}));
    assert!(report["available"].is_boolean(), "{report}");
    assert!(report["device_count"].is_u64(), "{report}");
    if report["available"] == json!(true) {
        let devices = report["devices"].as_array().expect("devices is an array");
        assert!(!devices.is_empty());
        assert_eq!(report["device_count"].as_u64(), Some(devices.len() as u64));
        let device = &devices[0];
        #[cfg(windows)]
        assert!(
            device["name"]
                .as_str()
                .is_some_and(|name| !name.trim().is_empty()),
            "{device}"
        );
        #[cfg(target_os = "linux")]
        assert!(
            device["path"].as_str().is_some_and(|p| p.starts_with("/dev/")),
            "a Linux capture device names a /dev path: {device}"
        );
        let formats = device["formats"].as_array().expect("formats is an array");
        assert!(!formats.is_empty(), "a present device reports formats");
        for format in formats {
            assert!(format["fourcc"].is_u64(), "every format carries a fourcc: {format}");
            assert!(
                format["name"].as_str().is_some_and(|n| !n.is_empty()),
                "every format carries a name: {format}"
            );
            assert!(format["sizes"].is_array(), "every format carries a sizes list: {format}");
        }
    } else {
        assert_eq!(report["status"], "unavailable", "{report}");
        assert_eq!(report["device_count"], json!(0));
        let message = report["message"].as_str().expect("the unavailability names a message");
        assert!(message.contains("UVC"), "{message}");
        assert!(message.contains("HDMI"), "{message}");
        assert!(message.contains("grabber"), "{message}");
    }
}

#[test]
fn configure_persists_the_selection_and_status_reads_it_back() {
    let work = Work::new("configure");
    let _lock = device_lock();
    let Some(device) = first_device(&work) else {
        eprintln!("skipping: no capture device present");
        return;
    };
    let path = ensure_writer(&device);

    // Pick a concrete frame size the attached device actually delivers.
    let (width, height, pixel_format) = deliverable_selection(&work, &path);

    let configured = work.vcam(json!({
        "action": "configure",
        "device": path,
        "width": width,
        "height": height,
        "pixel_format": pixel_format,
        "frame_rate": "30/1",
    }));
    assert_eq!(configured["status"], "configured", "{configured}");
    assert_eq!(configured["available"], true, "{configured}");
    assert_eq!(configured["width"], json!(width), "{configured}");
    assert_eq!(configured["height"], json!(height), "{configured}");
    assert_eq!(configured["pixel_format"], json!(pixel_format), "{configured}");

    // The selection persists to the overrides layer of studio.json.
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(work.file("studio.json")).unwrap()).unwrap();
    let overrides = saved["overrides"].as_object().expect("studio.json carries overrides");
    assert_eq!(overrides["video_capture_device.width"], json!(width));
    assert_eq!(overrides["video_capture_device.height"], json!(height));
    assert_eq!(overrides["video_capture_device.pixel_format"], json!(pixel_format));
    assert_eq!(overrides["video_capture_device.device"], json!(path));

    // A fresh process reads the persisted selection back through status.
    let status = work.vcam(json!({"action": "status"}));
    assert_eq!(status["status"], "idle", "{status}");
    assert_eq!(status["available"], true, "{status}");
    assert_eq!(status["width"], json!(width), "{status}");
    assert_eq!(status["height"], json!(height), "{status}");
    assert_eq!(status["pixel_format"], json!(pixel_format), "{status}");
}

#[test]
fn controls_report_the_camera_controls_a_device_exposes() {
    let work = Work::new("controls");
    let _lock = device_lock();
    let Some(_device) = first_device(&work) else {
        eprintln!("skipping: no capture device present");
        return;
    };
    let path = ensure_writer(&_device);
    let (width, height, pixel_format) = deliverable_selection(&work, &path);
    let report = work.vcam(json!({"action": "controls","device":path,"width":width,"height":height,"pixel_format":pixel_format,"frame_rate":"30/1"}));
    assert_eq!(report["status"], "reported", "{report}");
    assert_eq!(report["available"], true, "{report}");
    let controls = report["controls"].as_array().expect("controls is an array");
    // A v4l2loopback device exposes no exposure / white balance / gain / focus
    // controls, so an empty report is honest; a real camera populates some.
    for control in controls {
        assert!(control["control"].as_str().is_some_and(|c| !c.is_empty()));
        assert!(control["minimum"].is_i64() || control["minimum"].is_f64());
        assert!(control["maximum"].is_i64() || control["maximum"].is_f64());
    }
}

#[test]
fn an_unknown_action_is_refused_and_names_the_field() {
    let work = Work::new("unknown");
    let _lock = device_lock();
    let out = work
        .cmd()
        .args(["--video_capture_device", r#"{"action":"nonsense"}"#])
        .output()
        .expect("the CLI runs");
    assert!(!out.status.success(), "an unknown action is refused");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("Invalid action") && text.contains("nonsense"),
        "the refusal names the rejected action: {text}"
    );
    assert!(
        text.contains("video_capture_device.action"),
        "the refusal names the offending field: {text}"
    );
}

#[test]
fn a_live_recording_moves_device_frames_into_a_container() {
    let work = Work::new("recording");
    let _lock = device_lock();
    let Some(device) = first_device(&work) else {
        eprintln!("skipping: no capture device present");
        return;
    };
    let path = ensure_writer(&device);

    let output = work.file("capture.mp4");
    let server = McpServer::start(&work);

    // Configure the exact selection the attached writer drives, then start a
    // live recording over the RPC surface and stop it explicitly.
    let (width, height, pixel_format) = deliverable_selection(&work, &path);
    let configured = server.call_ok(
        "video_capture_device",
        json!({
            "action": "configure",
            "device": path,
            "width": width,
            "height": height,
            "pixel_format": pixel_format,
            "frame_rate": "30/1",
        }),
    );
    assert_eq!(configured["status"], "configured", "{configured}");

    let started = server.call_ok(
        "video_capture_device",
        json!({"action": "start", "output": output.display().to_string()}),
    );
    assert_eq!(started["status"], "recording", "{started}");
    assert_eq!(started["available"], true, "{started}");

    // Let the worker pull real frames from the device for a couple of seconds.
    thread::sleep(Duration::from_millis(2500));

    let stopped = server.call_ok("video_capture_device", json!({"action": "stop"}));
    assert_eq!(stopped["status"], "stopped", "{stopped}");
    let frames = stopped["frames"].as_u64().expect("the stop report counts frames");
    assert!(frames > 0, "the device delivered frames into the recording: {stopped}");

    // The container holds real encoded media, not just a header.
    let size = fs::metadata(&output).expect("the recording file exists").len();
    assert!(size > 32, "the recording grew past its header ({size} bytes)");

    // A second stop in the same live process reports idle, not a stale receipt.
    let idle = server.call_ok("video_capture_device", json!({"action": "stop"}));
    assert_eq!(idle["status"], "idle", "{idle}");
    assert_eq!(idle["recording"], false, "{idle}");
}
