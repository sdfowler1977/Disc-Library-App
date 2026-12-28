//! End-to-end coverage for the native audio input capture source.
//!
//! Every case drives the real shipped binary over the command line and over
//! the served JSON-RPC MCP surface, and reads the recorded audio back off the
//! filesystem: the RIFF/WAVE magic bytes, the fmt and data chunk fields, the
//! frame count against the requested length and the channel count the device
//! was asked for. Nothing is mocked. The devices are the ones the desktop
//! audio runtime of this machine offers, and the file is the product's own.
//!
//! A machine that offers no input device at all is the other half of the
//! contract: the capture is refused with the scoped failure, nothing is
//! written, and the enumeration that follows still answers, so no other
//! source of a session is degraded.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

/// The operation the audio input capture surface is reached through.
const OPERATION: &str = "audio_input_capture";

/// The devices of one machine are shared, so the cases that open a device
/// take turns.
static DEVICES: Mutex<()> = Mutex::new(());

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// One scratch folder: a data folder for the product's settings and a
/// recordings folder the captures land in.
struct Scratch {
    root: PathBuf,
    data: PathBuf,
    recordings: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "disc-library-audio-input-e2e-{}-{}",
            std::process::id(),
            SCRATCHES.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&root).expect("the scratch root is created");
        let data = root.join("data");
        let recordings = root.join("recordings");
        for dir in [&data, &recordings] {
            fs::create_dir_all(dir).expect("every scratch folder is created");
        }
        Self {
            root,
            data,
            recordings,
        }
    }

    /// The environment every run of the shipped binary sees: an empty
    /// environment plus this scratch data folder and the live session's
    /// runtime directory, so no setting from the live home reaches the test.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", &self.data)
            .env("HOME", &self.data)
            .env("XDG_RUNTIME_DIR", runtime_dir());
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(value) = std::env::var_os(key) {
                    command.env(key, value);
                }
            }
            command.env("USERPROFILE", &self.data);
        }
        command.current_dir(&self.data);
        command
    }

    fn operation(&self, input: Value) -> Value {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "the operation failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("the operation reports JSON")
    }

    fn operation_error(&self, input: Value) -> String {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            !output.status.success(),
            "the operation was expected to be refused"
        );
        String::from_utf8_lossy(&output.stderr).trim().to_owned()
    }

    fn try_operation(&self, input: Value) -> Result<Value, String> {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        if output.status.success() {
            serde_json::from_slice(&output.stdout)
                .map_err(|error| format!("the operation stdout is not JSON: {error}"))
        } else {
            Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
        }
    }

    /// The devices this machine offers, as the operation reports them.
    fn devices(&self) -> Vec<Value> {
        let listed = self.operation(json!({"action": "list_devices"}));
        let devices = listed["devices"]
            .as_array()
            .expect("the device list is an array")
            .clone();
        assert_eq!(
            listed["count"].as_u64(),
            Some(devices.len() as u64),
            "the count names the devices: {listed}"
        );
        devices
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_AUDIO_INPUT_E2E").is_none() {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

/// The session runtime directory this test process lives in. PipeWire places
/// its server socket there, so the shipped binary must see it.
fn runtime_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(output) = Command::new("id").arg("-u").output() {
        if output.status.success() {
            let uid = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            let dir = PathBuf::from(format!("/run/user/{uid}"));
            if dir.is_dir() {
                return dir;
            }
        }
    }
    PathBuf::from("/run/user/0")
}

/// What a RIFF WAVE file carries.
#[derive(Debug)]
struct Wav {
    sample_rate: u32,
    channels: u16,
    bits: u16,
    frames: usize,
    peak: f32,
}

/// Read a RIFF WAVE file the product wrote and measure what it carries.
fn parse_wav(path: &Path) -> Wav {
    let bytes = fs::read(path).expect("the capture landed");
    assert!(bytes.len() >= 44, "the capture carries a header");
    assert_eq!(&bytes[0..4], b"RIFF", "the capture is a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "the capture is a WAVE file");
    assert_eq!(&bytes[12..16], b"fmt ", "the capture carries a fmt chunk");
    assert_eq!(&bytes[36..40], b"data", "the capture carries a data chunk");
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    let format_tag = u16::from_le_bytes([bytes[20], bytes[21]]);
    let data_bytes = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
    assert_eq!(
        data_bytes + 44,
        bytes.len(),
        "the data chunk names the bytes the file carries"
    );
    let body = &bytes[44..];
    let bytes_per_sample = usize::from((bits / 8).max(1));
    let mut peak = 0f32;
    match (format_tag, bits) {
        (1, 16) => {
            for chunk in body.chunks_exact(2) {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
                peak = peak.max((sample as f32 / 32768.0).abs());
            }
        }
        (1, 24) => {
            for chunk in body.chunks_exact(3) {
                let sign = if (chunk[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let s24 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], sign]);
                peak = peak.max((s24 as f64 / 8_388_608.0).abs() as f32);
            }
        }
        (1, 32) => {
            for chunk in body.chunks_exact(4) {
                let s32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                peak = peak.max((s32 as f64 / 2_147_483_648.0).abs() as f32);
            }
        }
        (3, 32) => {
            for chunk in body.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                peak = peak.max(v.abs());
            }
        }
        _ => panic!("unexpected WAVE format tag {format_tag} / {bits} bits"),
    }
    Wav {
        sample_rate,
        channels,
        bits,
        frames: data_bytes / bytes_per_sample / usize::from(channels.max(1)),
        peak,
    }
}

/// The first device of the list that hands over audio, if any.
///
/// A device can be offered and still hand over nothing: the desktop runtime
/// may hold the hardware already. The capture is only measured on a device
/// that really delivers.
fn working_device(scratch: &Scratch, devices: &[Value]) -> Option<String> {
    for device in devices {
        let id = device["id"].as_str().unwrap_or_default();
        if id.is_empty() {
            continue;
        }
        let Ok(report) =
            scratch.try_operation(json!({"action": "probe", "device": id, "duration_ms": 300}))
        else {
            continue;
        };
        if report["frames"].as_u64().unwrap_or(0) > 0 {
            return Some(id.to_owned());
        }
    }
    None
}

/// The served MCP surface of the shipped binary.
struct LiveServer {
    child: std::process::Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(root: &Path) -> Self {
        let data = root.join("data");
        let port = free_port();
        // The served surface only starts once the shipped settings turn MCP
        // on, exactly as the Connections panel does.
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).expect("the MCP switch is written");
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", &data)
            .env("HOME", &data)
            .env("XDG_RUNTIME_DIR", runtime_dir())
            .arg("--serve")
            .arg(port.to_string())
            .current_dir(&data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(value) = std::env::var_os(key) {
                    command.env(key, value);
                }
            }
            command.env("USERPROFILE", &data);
        }
        let mut child = command.spawn().expect("the served process starts");
        let stdout = child.stdout.as_mut().expect("the served stdout");
        let mut lines = BufReader::new(stdout);
        let mut banner = String::new();
        lines.read_line(&mut banner).expect("the served banner");
        let endpoint = banner
            .split_whitespace()
            .find(|word| word.contains("/mcp"))
            .unwrap_or_else(|| panic!("the served banner names an endpoint: {banner}"))
            .to_owned();
        assert!(endpoint.contains("127.0.0.1"), "the endpoint is local");
        let key_path = data.join("server.key");
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(text) = fs::read_to_string(&key_path) {
                key = text.trim().to_owned();
                if !key.is_empty() {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(!key.is_empty(), "the served key was written");
        Self {
            child,
            port,
            key,
        }
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the port answers");
        stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Authorization: Bearer {key}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {len}\r\n\
             Connection: close\r\n\
             \r\n\
             {body}",
            port = self.port,
            key = self.key,
            len = body.len(),
        )
        .expect("the request is written");
        stream.flush().expect("the request is flushed");
        let mut raw = Vec::new();
        BufReader::new(stream)
            .read_to_end(&mut raw)
            .expect("the response is read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let split = text
            .find("\r\n\r\n")
            .expect("the served surface answers with a header block");
        let head = &text[..split];
        let body = &text[split + 4..];
        assert!(
            head.contains("200"),
            "the served surface refused the request: {head}"
        );
        serde_json::from_str(body).expect("the response is JSON")
    }

    fn call(&self, tool: &str, input: Value) -> Value {
        let response = self.request(
            "tools/call",
            json!({"name": tool, "arguments": {"input": input}}),
        );
        assert!(
            response["result"]["isError"] != true,
            "the served call was refused: {response}"
        );
        response["result"]["structuredContent"].clone()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is reserved");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}

/// The operation is published with the fields and the actions it accepts, so
/// a client can drive it without reading the source.
#[test]
fn the_served_catalog_publishes_the_operation_with_its_fields() {
    let scratch = Scratch::new();
    let server = LiveServer::start(&scratch.root);
    let tools = server.request("tools/list", json!({}))["result"]["tools"].clone();
    let tools = tools.as_array().expect("the catalog is an array");
    let entry = tools
        .iter()
        .find(|tool| tool["name"] == OPERATION)
        .unwrap_or_else(|| panic!("the catalog publishes {OPERATION}"));
    let schema = &entry["inputSchema"];
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    for field in [
        "action",
        "device",
        "sample_rate",
        "channels",
        "sample_format",
        "gain_db",
        "duration_ms",
        "frames",
        "stall_timeout_ms",
        "mid_stream_stall_timeout_ms",
        "output",
        "overwrite",
    ] {
        assert!(
            direct["properties"].get(field).is_some(),
            "the published schema carries {field}: {schema}"
        );
    }
    let actions = direct["properties"]["action"]["enum"]
        .as_array()
        .expect("the action is an enumeration");
    for action in ["list_devices", "capture", "probe"] {
        assert!(
            actions.iter().any(|value| value == action),
            "the published actions carry {action}: {actions:?}"
        );
    }
    assert_eq!(
        direct["additionalProperties"],
        json!(false),
        "the published schema refuses a field it does not know: {schema}"
    );
}

/// The enumeration names the input devices this machine offers, and every
/// device carries the facts a capture needs.
#[test]
fn the_device_list_names_the_input_devices_this_machine_offers() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let devices = scratch.devices();
    for device in &devices {
        let id = device["id"].as_str().expect("the device is named");
        assert!(!id.trim().is_empty(), "the device carries an identifier");
        let backend = device["backend"].as_str().expect("the device names a backend");
        assert!(
            ["alsa", "pipewire", "pulseaudio", "wasapi"].contains(&backend),
            "the device names a runtime backend: {device}"
        );
        let min_ch = device["min_channels"].as_u64().unwrap_or(0);
        let max_ch = device["max_channels"].as_u64().unwrap_or(0);
        if min_ch == 0 {
            // Undiscovered hardware bounds must stay zeroed/empty, never fabricated.
            assert_eq!(max_ch, 0, "undiscovered max_channels must be 0: {device}");
            assert_eq!(
                device["channels"].as_u64().unwrap_or(0),
                0,
                "undiscovered channels must be 0: {device}"
            );
            assert_eq!(
                device["sample_rate"].as_u64().unwrap_or(0),
                0,
                "undiscovered sample_rate must be 0: {device}"
            );
            assert!(
                device["sample_formats"]
                    .as_array()
                    .is_some_and(|a| a.is_empty()),
                "undiscovered sample_formats must be empty: {device}"
            );
        } else {
            assert!(
                device["channels"].as_u64().unwrap_or(0) >= 1,
                "the device carries a channel count: {device}"
            );
            assert!(
                device["sample_rate"].as_u64().unwrap_or(0) >= 8_000,
                "the device carries a sample rate: {device}"
            );
        }
        assert!(
            device["is_default"].is_boolean(),
            "the device says whether it is the default: {device}"
        );
    }
    // The identifiers name the same devices the list offers, so a capture
    // can be asked for one of them.
    let identifiers: Vec<&str> = devices
        .iter()
        .map(|device| device["id"].as_str().unwrap_or_default())
        .collect();
    let mut sorted = identifiers.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        identifiers.len(),
        "every device is named once: {identifiers:?}"
    );
}

/// A capture from a device this machine offers lands as a real WAVE file
/// that carries the format the request asked for.
#[test]
fn a_capture_writes_a_real_wave_file_from_the_chosen_device() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let devices = scratch.devices();
    if devices.is_empty() {
        // A machine without an input device refuses the capture with the
        // scoped failure and writes nothing.
        let output = scratch.recordings.join("never-written.wav");
        let error = scratch.operation_error(json!({
            "action": "capture",
            "duration_ms": 200,
            "output": output.display().to_string(),
        }));
        assert!(
            error.contains("No audio input device is present"),
            "the no-device failure is scoped to the capture: {error}"
        );
        assert!(
            !output.exists(),
            "a refused capture writes no file: {}",
            output.display()
        );
        // The enumeration still answers, so no other source is degraded.
        let listed = scratch.operation(json!({"action": "list_devices"}));
        assert_eq!(listed["count"], json!(0));
        return;
    }

    let device = match working_device(&scratch, &devices) {
        Some(device) => device,
        None => {
            // Every device of this machine is offered but hands over nothing.
            // The capture is refused with the scoped failure and writes no
            // file, rather than reporting an empty recording as a capture.
            let output = scratch.recordings.join("silent.wav");
            let error = scratch.operation_error(json!({
                "action": "capture",
                "device": devices[0]["id"],
                "duration_ms": 400,
                "output": output.display().to_string(),
            }));
            assert!(
                error.contains("delivered no audio"),
                "a device that delivers nothing is refused: {error}"
            );
            assert!(
                !output.exists(),
                "a refused capture writes no file: {}",
                output.display()
            );
            return;
        }
    };
    let output = scratch.recordings.join("capture.wav");
    let reported = scratch.operation(json!({
        "action": "capture",
        "device": device,
        "sample_rate": 48_000,
        "channels": 2,
        "gain_db": 0,
        "duration_ms": 800,
        "output": output.display().to_string(),
    }));
    assert_eq!(
        reported["device"].as_str(),
        Some(device.as_str()),
        "the report names the device the request asked for: {reported}"
    );
    assert_eq!(
        reported["sample_rate"].as_u64(),
        Some(48_000),
        "the report names the rate the request asked for: {reported}"
    );
    assert_eq!(
        reported["output"].as_str(),
        Some(output.display().to_string().as_str()),
        "the report names the file it wrote: {reported}"
    );
    let frames = reported["frames"].as_u64().expect("the report counts frames");
    assert_eq!(frames, 38_400, "the capture delivers exact requested frames: {reported}");
    let duration = reported["duration_ms"].as_u64().expect("the report measures time");
    assert_eq!(
        duration, 800,
        "the capture reports exact duration for the captured frames: {reported}"
    );
    let rms_db = reported["rms_db"].as_f64().expect("the report measures rms_db");
    assert!(
        rms_db <= 0.01,
        "multichannel RMS must never exceed 0 dBFS: {reported}"
    );

    let wav = parse_wav(&output);
    assert_eq!(wav.sample_rate, 48_000, "the file carries the rate");
    assert_eq!(wav.bits, 16, "the file carries 16 bit samples");
    assert_eq!(wav.channels, 2, "the file honors the requested channel count");
    assert_eq!(
        reported["channels"].as_u64(),
        Some(u64::from(wav.channels)),
        "the file carries the channel count the report named: {reported}"
    );
    assert_eq!(
        wav.frames as u64,
        frames,
        "the file carries the frames the report counted"
    );
    assert!(
        wav.peak <= 1.0,
        "the file carries samples inside the format: {}",
        wav.peak
    );

    // Verify 24-bit sample format, explicit frame count, and requested mono channel count.
    let output_24 = scratch.recordings.join("capture-24bit-mono.wav");
    let rep24 = scratch.operation(json!({
        "action": "capture",
        "device": device,
        "sample_rate": 48_000,
        "channels": 1,
        "sample_format": "s24le",
        "frames": 9_600,
        "output": output_24.display().to_string(),
    }));
    assert_eq!(rep24["sample_format"], json!("s24le"));
    assert_eq!(rep24["channels"], json!(1));
    assert_eq!(rep24["frames"], json!(9_600));
    let wav24 = parse_wav(&output_24);
    assert_eq!(wav24.bits, 24, "24-bit capture writes 24-bit WAVE");
    assert_eq!(wav24.channels, 1, "requested mono channel count is honored");
    assert_eq!(wav24.frames, 9_600, "explicit frame count is honored");
}

/// The probe action measures the chosen device without writing a file.
#[test]
fn the_probe_action_measures_the_device_without_writing_a_file() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let devices = scratch.devices();
    if devices.is_empty() {
        let error = scratch.operation_error(json!({"action": "probe", "duration_ms": 200}));
        assert!(
            error.contains("No audio input device is present"),
            "the no-device failure is scoped to the capture: {error}"
        );
        return;
    }
    let device = match working_device(&scratch, &devices) {
        Some(device) => device,
        None => {
            // No device of this machine delivers audio, so the probe is
            // refused with the scoped failure.
            let error = scratch.operation_error(json!({
                "action": "probe",
                "device": devices[0]["id"],
                "duration_ms": 400,
            }));
            assert!(
                error.contains("delivered no audio"),
                "a device that delivers nothing is refused: {error}"
            );
            return;
        }
    };
    let before = scratch.recordings.read_dir().map(|d| d.count()).unwrap_or(0);
    let reported = scratch.operation(json!({
        "action": "probe",
        "device": device,
        "duration_ms": 400,
    }));
    assert!(
        reported["frames"].as_u64().unwrap_or(0) > 0,
        "the probe heard the device: {reported}"
    );
    assert!(
        reported["peak"].as_f64().is_some(),
        "the probe reports the level: {reported}"
    );
    assert!(
        reported["output"].is_null(),
        "the probe writes no file: {reported}"
    );
    let after = scratch.recordings.read_dir().map(|d| d.count()).unwrap_or(0);
    assert_eq!(before, after, "the probe left the folder alone");
}

/// A device this machine does not offer is refused with the scoped failure,
/// and the refusal writes nothing and leaves the other sources alone.
#[test]
fn a_device_the_machine_does_not_offer_is_refused_and_writes_nothing() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let output = scratch.recordings.join("refused.wav");
    let devices = scratch.devices();
    let error = scratch.operation_error(json!({
        "action": "capture",
        "device": "no-such-input-device",
        "duration_ms": 200,
        "output": output.display().to_string(),
    }));
    if devices.is_empty() {
        assert!(
            error.contains("No audio input device"),
            "a device-less host reports no audio input device: {error}"
        );
    } else {
        assert!(
            error.contains("no-such-input-device") && error.contains("not available"),
            "the refusal names the device it could not open: {error}"
        );
    }
    assert!(
        !output.exists(),
        "a refused capture writes no file: {}",
        output.display()
    );
    // The enumeration still answers after the refusal, so the failure is
    // scoped to the capture.
    let listed = scratch.operation(json!({"action": "list_devices"}));
    assert!(listed["devices"].is_array(), "the enumeration still answers");
}

/// Every malformed request is refused with an explanation before anything is
/// written, whether the machine has an input device or not.
#[test]
fn malformed_requests_are_refused_before_anything_is_written() {
    let scratch = Scratch::new();
    let output = scratch.recordings.join("never-written.wav");
    let path = output.display().to_string();
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"action": "capture", "sample_rate": 0, "output": path}),
            "sample rate",
        ),
        (
            json!({"action": "capture", "channels": 0, "output": path}),
            "channel count",
        ),
        (
            json!({"action": "capture", "sample_format": "bogus", "output": path}),
            "sample_format",
        ),
        (
            json!({"action": "capture", "duration_ms": 0, "output": path}),
            "duration",
        ),
        (
            json!({"action": "capture", "frames": 0, "output": path}),
            "frame count",
        ),
        (
            json!({"action": "capture", "gain_db": "loud", "output": path}),
            "gain",
        ),
        (json!({"action": "capture"}), "output"),
        (json!({"action": "no_such_action"}), "action"),
        (json!({}), "action"),
    ];
    for (request, subject) in cases {
        let error = scratch.operation_error(request.clone());
        assert!(
            !error.is_empty(),
            "the refusal explains itself: {request} was accepted"
        );
        assert!(
            error.to_lowercase().contains(subject),
            "the refusal names {subject}: {error}"
        );
        assert!(
            !output.exists(),
            "a refused request writes no file: {request}"
        );
    }
}

/// The saved capture preferences fill the fields a request leaves out, so a
/// capture the operator runs without naming a device uses the device they
/// chose.
#[test]
fn saved_capture_preferences_fill_the_omitted_request_fields() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let devices = scratch.devices();
    if devices.is_empty() {
        // Nothing to fill on a machine without an input device.
        return;
    }
    let Some(device) = working_device(&scratch, &devices) else {
        // A machine whose devices hand over nothing has nothing to capture.
        return;
    };
    for pair in [
        format!("capture.audio_input_device={device}"),
        "capture.audio_input_sample_rate_hz=48000".to_owned(),
        "capture.audio_input_channels=2".to_owned(),
        "capture.audio_input_gain_db=-6".to_owned(),
        "capture.audio_input_stall_timeout_ms=7500".to_owned(),
        "capture.audio_input_mid_stream_stall_timeout_ms=9000".to_owned(),
    ] {
        let output = scratch
            .command()
            .arg("--settings-set")
            .arg(&pair)
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "--settings-set {pair} succeeds: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let output = scratch.recordings.join("filled.wav");
    let reported = scratch.operation(json!({
        "action": "capture",
        "duration_ms": 800,
        "output": output.display().to_string(),
    }));
    assert_eq!(
        reported["device"].as_str(),
        Some(device.as_str()),
        "the saved device fills the omitted request field: {reported}"
    );
    assert_eq!(
        reported["sample_rate"].as_u64(),
        Some(48_000),
        "the saved rate fills the omitted request field: {reported}"
    );
    assert_eq!(
        reported["channels"].as_u64(),
        Some(2),
        "the saved channel count fills the omitted request field: {reported}"
    );
    let wav = parse_wav(&output);
    assert_eq!(wav.sample_rate, 48_000, "the file carries the saved rate");
    assert_eq!(
        reported["channels"].as_u64(),
        Some(u64::from(wav.channels)),
        "the file carries the saved channel count: {reported}"
    );
}

/// The served surface runs the operation: it enumerates the devices and
/// captures one of them into a real file.
#[test]
fn the_served_mcp_surface_runs_the_capture() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let server = LiveServer::start(&scratch.root);
    let listed = server.call(OPERATION, json!({"action": "list_devices"}));
    let devices = listed["devices"]
        .as_array()
        .expect("the served enumeration is an array")
        .clone();
    assert_eq!(
        listed["count"].as_u64(),
        Some(devices.len() as u64),
        "the served count names the devices: {listed}"
    );
    if devices.is_empty() {
        let response = server.request(
            "tools/call",
            json!({
                "name": OPERATION,
                "arguments": {"input": {"action": "capture", "duration_ms": 200,
                    "output": scratch.recordings.join("never-written.wav").display().to_string()}},
            }),
        );
        assert_eq!(
            response["result"]["isError"],
            json!(true),
            "the served capture is refused without a device: {response}"
        );
        return;
    }
    let device = match working_device(&scratch, &devices) {
        Some(device) => device,
        None => {
            // No device of this machine delivers audio, so the served
            // capture is refused the same way the command line refuses it.
            let response = server.request(
                "tools/call",
                json!({
                    "name": OPERATION,
                    "arguments": {"input": {"action": "capture",
                        "device": devices[0]["id"],
                        "duration_ms": 400,
                        "output": scratch.recordings.join("never-written.wav")
                            .display().to_string()}},
                }),
            );
            assert_eq!(
                response["result"]["isError"],
                json!(true),
                "the served capture is refused without audio: {response}"
            );
            return;
        }
    };
    let output = scratch.recordings.join("served.wav");
    let reported = server.call(
        OPERATION,
        json!({
            "action": "capture",
            "device": device,
            "sample_rate": 48_000,
            "channels": 2,
            "duration_ms": 800,
            "output": output.display().to_string(),
        }),
    );
    assert_eq!(
        reported["device"].as_str(),
        Some(device.as_str()),
        "the served capture names the device: {reported}"
    );
    let frames = reported["frames"].as_u64().expect("the served report counts frames");
    assert!(frames > 0, "the served capture heard the device: {reported}");
    let wav = parse_wav(&output);
    assert_eq!(
        wav.frames as u64,
        frames,
        "the served capture wrote the frames it reported"
    );
}

/// Capturing from the host default device (omitted or `"default"`) and from a
/// direct ALSA hardware node (when offered) both deliver real 24-bit WAVE files.
#[test]
fn default_device_and_direct_alsa_capture_deliver_real_24bit_audio() {
    let _devices = DEVICES.lock().unwrap_or_else(|error| error.into_inner());
    let scratch = Scratch::new();
    let devices = scratch.devices();
    if devices.is_empty() {
        return;
    }

    // 1. Capture via explicit `"default"` in 24-bit PCM.
    let default_wav_path = scratch.recordings.join("default-24bit.wav");
    let default_rep = scratch.operation(json!({
        "action": "capture",
        "device": "default",
        "sample_rate": 48_000,
        "channels": 2,
        "sample_format": "s24le",
        "frames": 4_800,
        "output": default_wav_path.display().to_string(),
    }));
    assert_eq!(default_rep["sample_format"], json!("s24le"));
    assert_eq!(default_rep["sample_rate"], json!(48_000));
    assert_eq!(default_rep["channels"], json!(2));
    assert_eq!(default_rep["frames"], json!(4_800));
    let default_wav = parse_wav(&default_wav_path);
    assert_eq!(default_wav.sample_rate, 48_000);
    assert_eq!(default_wav.channels, 2);
    assert_eq!(default_wav.bits, 24);
    assert_eq!(default_wav.frames, 4_800);

    // 2. Capture via omitted `device` (follows host default) in 24-bit PCM.
    let omitted_wav_path = scratch.recordings.join("omitted-default-24bit.wav");
    let omitted_rep = scratch.operation(json!({
        "action": "capture",
        "sample_rate": 48_000,
        "channels": 2,
        "sample_format": "s24le",
        "frames": 4_800,
        "output": omitted_wav_path.display().to_string(),
    }));
    assert_eq!(omitted_rep["sample_format"], json!("s24le"));
    assert_eq!(omitted_rep["frames"], json!(4_800));
    let omitted_wav = parse_wav(&omitted_wav_path);
    assert_eq!(omitted_wav.bits, 24);
    assert_eq!(omitted_wav.frames, 4_800);

    // 3. Direct ALSA hardware capture in 24-bit PCM when ALSA devices are present.
    let alsa_devices: Vec<&str> = devices
        .iter()
        .filter(|d| d["backend"] == json!("alsa"))
        .filter_map(|d| d["id"].as_str())
        .collect();
    if !alsa_devices.is_empty() {
        let mut alsa_succeeded = false;
        for alsa_id in &alsa_devices {
            let alsa_wav_path = scratch.recordings.join(format!(
                "alsa-{}-24bit.wav",
                alsa_id.replace([':', ','], "_")
            ));
            if let Ok(rep) = scratch.try_operation(json!({
                "action": "capture",
                "device": alsa_id,
                "sample_rate": 48_000,
                "channels": 2,
                "sample_format": "s24le",
                "frames": 4_800,
                "output": alsa_wav_path.display().to_string(),
            })) {
                assert_eq!(rep["backend"], json!("alsa"));
                assert_eq!(rep["device"], json!(alsa_id));
                assert_eq!(rep["sample_format"], json!("s24le"));
                assert_eq!(rep["frames"], json!(4_800));
                let wav = parse_wav(&alsa_wav_path);
                assert_eq!(wav.sample_rate, 48_000);
                assert_eq!(wav.channels, 2);
                assert_eq!(wav.bits, 24);
                assert_eq!(wav.frames, 4_800);
                alsa_succeeded = true;
                break;
            }
        }
        assert!(
            alsa_succeeded,
            "at least one enumerated ALSA capture device must deliver real 24-bit audio: {alsa_devices:?}"
        );
    }
}

/// Stall timeout settings persist without artificial bounds, are rejected when
/// negative, and are accepted by CLI capture/probe dispatch (never rejected as
/// unknown fields).
#[test]
fn stall_timeout_settings_round_trip_and_cli_accepts_them() {
    let scratch = Scratch::new();

    for (key, value) in [
        ("capture.audio_input_stall_timeout_ms", "25"),
        ("capture.audio_input_mid_stream_stall_timeout_ms", "90000"),
        ("capture.audio_input_stall_timeout_ms", "0"),
        ("capture.audio_input_mid_stream_stall_timeout_ms", "0"),
    ] {
        let out = scratch
            .command()
            .arg("--settings-set")
            .arg(format!("{key}={value}"))
            .output()
            .expect("the shipped binary runs");
        assert!(
            out.status.success(),
            "--settings-set {key}={value} must succeed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let get = scratch
            .command()
            .arg("--settings-get")
            .arg(key)
            .output()
            .expect("the shipped binary runs");
        assert!(
            get.status.success(),
            "--settings-get {key} must succeed: {}",
            String::from_utf8_lossy(&get.stderr)
        );
        let stdout = String::from_utf8_lossy(&get.stdout);
        assert!(
            stdout.contains(value),
            "expected {key}={value} in output, got: {stdout}"
        );
    }

    // Negative timeout values must be rejected.
    let bad = scratch
        .command()
        .arg("--settings-set")
        .arg("capture.audio_input_stall_timeout_ms=-10")
        .output()
        .expect("the shipped binary runs");
    assert!(
        !bad.status.success(),
        "negative stall timeout must be rejected"
    );

    // CLI dispatch must accept stall_timeout_ms and mid_stream_stall_timeout_ms on
    // capture and probe (failing only on the missing device, never as an unknown field).
    let out_path = scratch.recordings.join("timeout-probe.wav");
    for req in [
        json!({
            "action": "capture",
            "device": "definitely-missing-timeout-mic",
            "stall_timeout_ms": 30,
            "mid_stream_stall_timeout_ms": 60,
            "output": out_path.display().to_string(),
        }),
        json!({
            "action": "probe",
            "device": "definitely-missing-timeout-mic",
            "stall_timeout_ms": 0,
            "mid_stream_stall_timeout_ms": 120_000,
        }),
    ] {
        let err = scratch
            .try_operation(req)
            .expect_err("missing device must fail scoped capture/probe");
        assert!(
            !err.contains("Unknown") && !err.contains("does not accept"),
            "CLI must accept stall timeout fields, got: {err}"
        );
    }
}
