//! End-to-end frame processing through the shipped CLI and local RPC server.

use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let base = std::env::temp_dir();
        let _ = fs::create_dir_all(&base);
        let pid = std::process::id();
        for attempt in 0..1024u32 {
            let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = base.join(format!("disc-accelerator-{pid}-{nanos}-{seq}-{attempt}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("failed to create unique temp dir {}: {err}", path.display()),
            }
        }
        panic!("exhausted attempts to create unique temp directory");
    }
}

impl Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<OsStr> for TempDir {
    fn as_ref(&self) -> &OsStr {
        self.path.as_os_str()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn data_dir() -> TempDir {
    TempDir::new()
}

fn frame(path: &Path, width: usize, height: usize) -> Vec<u8> {
    let mut samples = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let v = ((x * 17 + y * 31 + (x / 7) * 13) % 256) as u8;
            samples.extend_from_slice(&[v, v, v]);
        }
    }
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(&samples);
    fs::write(path, bytes).unwrap();
    samples
}

fn color_frame(path: &Path, width: usize, height: usize) -> Vec<u8> {
    let mut samples = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            samples.extend_from_slice(&[
                ((x * 17 + y * 3) % 256) as u8,
                ((x * 5 + y * 29 + 37) % 256) as u8,
                ((x * 11 + y * 7 + 113) % 256) as u8,
            ]);
        }
    }
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(&samples);
    fs::write(path, bytes).unwrap();
    samples
}

fn ppm(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap();
    let mut lines = bytes.splitn(4, |b| *b == b'\n');
    assert_eq!(lines.next(), Some(&b"P6"[..]));
    let dims = std::str::from_utf8(lines.next().unwrap()).unwrap();
    let (w, h) = dims.split_once(' ').unwrap();
    assert_eq!(lines.next(), Some(&b"255"[..]));
    let pixels = lines.next().unwrap().to_vec();
    let (w, h) = (w.parse::<usize>().unwrap(), h.parse::<usize>().unwrap());
    assert_eq!(pixels.len(), w * h * 3);
    (w, h, pixels)
}

fn reference(
    src: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    scale: usize,
    channel: usize,
) -> u8 {
    let phase_x = x % scale;
    let phase_y = y % scale;
    let cx = x / scale;
    let cy = y / scale;
    let wx = if scale == 1 {
        [1, 6, 1]
    } else if phase_x == 0 {
        [1, 3, 0]
    } else {
        [0, 3, 1]
    };
    let wy = if scale == 1 {
        [1, 6, 1]
    } else if phase_y == 0 {
        [1, 3, 0]
    } else {
        [0, 3, 1]
    };
    let denom = if scale == 1 { 64 } else { 16 };
    let mut sum = 0usize;
    for (dy, &ay) in wy.iter().enumerate() {
        for (dx, &ax) in wx.iter().enumerate() {
            let sx = (cx as isize + dx as isize - 1).clamp(0, width as isize - 1) as usize;
            let sy = (cy as isize + dy as isize - 1).clamp(0, height as isize - 1) as usize;
            sum += src[(sy * width + sx) * 3 + channel] as usize * ax * ay;
        }
    }
    ((sum + denom / 2) / denom) as u8
}

fn check_frame(path: &Path, src: &[u8], width: usize, height: usize, scale: usize) {
    check_samples(path, src, width, height, scale, false);
}

fn check_samples(
    path: &Path,
    src: &[u8],
    width: usize,
    height: usize,
    scale: usize,
    _device: bool,
) {
    let (out_w, out_h, got) = ppm(path);
    assert_eq!((out_w, out_h), (width * scale, height * scale));
    // These coordinates straddle both scheduler tile boundaries and frame edges.
    for y in [
        0,
        1,
        8,
        9,
        10,
        128,
        254,
        255,
        256,
        257,
        out_h.saturating_sub(2),
        out_h.saturating_sub(1),
    ] {
        for x in [
            0,
            1,
            8,
            9,
            10,
            128,
            254,
            255,
            256,
            257,
            out_w.saturating_sub(2),
            out_w.saturating_sub(1),
        ] {
            if x >= out_w || y >= out_h {
                continue;
            }
            for channel in 0..3 {
                let expected = if scale == 2 {
                    // Independent Catmull-Rom phases in exact 1/128 units.
                    let phase = [[-3, 29, 111, -9, 0], [0, -9, 111, 29, -3]];
                    let mut sum = 0i32;
                    for (ky, wy) in phase[y % 2].iter().enumerate() {
                        for (kx, wx) in phase[x % 2].iter().enumerate() {
                            let sx = (x / 2 + kx).saturating_sub(2).min(width - 1);
                            let sy = (y / 2 + ky).saturating_sub(2).min(height - 1);
                            sum += wx * wy * i32::from(src[(sy * width + sx) * 3 + channel]);
                        }
                    }
                    ((sum + 8192) / 16384).clamp(0, 255) as u8
                } else {
                    reference(src, width, height, x, y, scale, channel)
                };
                let actual = got[(y * out_w + x) * 3 + channel];
                assert!(
                    actual.abs_diff(expected) <= 2,
                    "sample ({x},{y},{channel}): {actual} != {expected}"
                );
            }
        }
    }
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

#[test]
fn cli_frame_cpu_fallback_and_configuration() {
    let data = data_dir();
    let input = data.join("input.ppm");
    let src = frame(&input, 260, 259);
    let probe = Command::new(binary())
        .args([
            "--accelerator",
            "cpu",
            "--accel-tile",
            "32",
            "--accel-halo",
            "2",
            "--accel-probe",
        ])
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe: Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(probe["selected"], "cpu");
    assert_eq!(probe["tile"], 32);
    for scale in [1, 2] {
        let out = data.join(format!("scale-{scale}"));
        let run = Command::new(binary())
            .args([
                "--accelerator",
                "cpu",
                "--accel-tile",
                "32",
                "--accel-halo",
                "2",
                "--accel-bench",
            ])
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .arg("--scale")
            .arg(scale.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let report: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(report["backend"], "cpu");
        assert_eq!(
            (report["width"].as_u64(), report["height"].as_u64()),
            (Some((260 * scale) as u64), Some((259 * scale) as u64))
        );
        assert!(report["tiles"].as_u64().unwrap() > 1);
        check_frame(&out.join("frame.ppm"), &src, 260, 259, scale);
    }
    let bad = Command::new(binary())
        .args(["--accelerator", "unknown", "--accel-probe"])
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .unwrap();
    assert!(!bad.status.success());
}

fn drain_pipe(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut drained = Vec::new();
        let _ = pipe.read_to_end(&mut drained);
        drained
    })
}

struct Server {
    child: Child,
    stdout_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
    stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
    port: u16,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stdout_drain.take() {
            let _ = drain.join();
        }
        if let Some(drain) = self.stderr_drain.take() {
            let _ = drain.join();
        }
    }
}
impl Server {
    fn start(data: &Path) -> Self {
        Self::start_with_env(data, &[], &[])
    }
    fn start_with_env(data: &Path, extra_env: &[(&str, &str)], removed_env: &[&str]) -> Self {
        if !data.join("settings").exists() {
            fs::write(
                data.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .unwrap();
        }
        let mut cmd = Command::new(binary());
        cmd.args(["--serve", "0"])
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for key in removed_env {
            cmd.env_remove(key);
        }
        for (key, value) in extra_env {
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().unwrap();
        // Always drain child stderr on a background thread so a 4 KB Windows
        // pipe buffer can never stall the server even when verbose diagnostics
        // are explicitly enabled.
        let stderr_drain = child.stderr.take().map(drain_pipe);
        let mut stdout_reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout_reader.read_line(&mut line).unwrap();
        let port = line
            .trim()
            .strip_prefix("http://127.0.0.1:")
            .and_then(|rest| rest.strip_suffix("/mcp"))
            .and_then(|raw| raw.parse::<u16>().ok())
            .filter(|&p| p != 0);
        let Some(port) = port else {
            let _ = child.kill();
            let _ = child.wait();
            let err = stderr_drain
                .and_then(|handle| handle.join().ok())
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
            panic!("--serve failed to print loopback address: {line:?} stderr={err:?}");
        };
        let stdout_drain = Some(drain_pipe(stdout_reader));
        let key = fs::read_to_string(data.join("server.key"))
            .unwrap()
            .trim()
            .to_string();
        Self {
            child,
            stdout_drain,
            stderr_drain,
            port,
            key,
        }
    }
    fn stop_and_collect_stderr(mut self) -> Vec<u8> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stdout_drain.take() {
            let _ = drain.join();
        }
        self.stderr_drain
            .take()
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default()
    }
    fn call(&self, name: &str, args: Value) -> Value {
        self.request(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}}))["result"].clone()
    }
    fn request(&self, message: Value) -> Value {
        let body = message.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", self.port, self.key, body.len(), body).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let at = raw.windows(4).position(|s| s == b"\r\n\r\n").unwrap() + 4;
        assert!(
            raw.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&raw)
        );
        serde_json::from_slice::<Value>(&raw[at..]).unwrap()
    }
}

#[test]
fn rpc_frame_and_failed_request_are_isolated() {
    let data = data_dir();
    let input = data.join("input.ppm");
    let src = frame(&input, 260, 259);
    let server = Server::start(&data);
    let base_rows: Vec<_> = fs::read_to_string(data.join("settings"))
        .unwrap()
        .lines()
        .take(16)
        .map(str::to_owned)
        .collect();
    assert_eq!(base_rows.len(), 15);
    let select = server.call(
        "accelerator.select",
        json!({"accelerator":"cpu","tile":32,"halo":2,"budget_ms":16.667}),
    );
    assert_ne!(select["isError"], true, "{select}");
    let after_rows: Vec<_> = fs::read_to_string(data.join("settings"))
        .unwrap()
        .lines()
        .take(16)
        .map(str::to_owned)
        .collect();
    assert_eq!(&after_rows[..15], base_rows.as_slice());
    assert_eq!(after_rows[15], "off");
    let probe = server.call("accelerator.probe", json!({}));
    assert_eq!(probe["structuredContent"]["selected"], "cpu");
    assert_eq!(probe["structuredContent"]["tile"], 32);
    let failed = server.call(
        "accelerator.bench",
        json!({"input":data.join("missing.ppm"),"out":data.join("bad")}),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    let out = data.join("rpc");
    let bench = server.call(
        "accelerator.bench",
        json!({"input":input,"out":out,"scale":2}),
    );
    assert_ne!(bench["isError"], true, "{bench}");
    assert_eq!(bench["structuredContent"]["backend"], "cpu");
    assert_eq!(bench["structuredContent"]["active_backend"], "cpu");
    assert_eq!(bench["structuredContent"]["device_tile_count"], 0);
    assert_eq!(
        bench["structuredContent"]["cpu_tile_count"],
        bench["structuredContent"]["tiles"]
    );
    assert_eq!(bench["structuredContent"]["width"], 520);
    assert_eq!(bench["structuredContent"]["height"], 518);
    check_frame(&out.join("frame.ppm"), &src, 260, 259, 2);
    let after = server.call("accelerator.probe", json!({}));
    assert_eq!(after["structuredContent"]["selected"], "cpu");
    assert_eq!(after["structuredContent"]["active_backend"], "cpu");
    assert_eq!(
        after["structuredContent"]["cpu_tile_count"],
        bench["structuredContent"]["tiles"]
    );
    drop(server);
    let restarted = Server::start(&data);
    let persisted = restarted.call("accelerator.probe", json!({}));
    assert_eq!(persisted["structuredContent"]["tile"], 32);
    assert_eq!(persisted["structuredContent"]["halo"], 2);
    assert_eq!(persisted["structuredContent"]["active_backend"], "none");
    let selection = restarted.call(
        "accelerator.select",
        json!({"accelerator":"gpu","tile":48,"halo":3,"budget_ms":23.5}),
    );
    assert_ne!(selection["isError"], true, "{selection}");
    drop(restarted);
    let final_server = Server::start(&data);
    let restored = final_server.call("accelerator.probe", json!({}));
    assert_eq!(restored["structuredContent"]["requested"], "gpu");
    assert_eq!(restored["structuredContent"]["tile"], 48);
    assert_eq!(restored["structuredContent"]["halo"], 3);
    assert_eq!(restored["structuredContent"]["budget_ms"], 23.5);
}

#[test]
fn denoise_rpc_is_registered_and_invalid_input_is_scoped() {
    let data = data_dir();
    let server = Server::start(&data);
    let catalog = server.request(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    assert!(catalog["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "denoise_grain.process"));
    let result = server.request(json!({"jsonrpc":"2.0","id":2,"method":"denoise_grain.process","params":{"width":1,"height":1,"rgba":"11223344","mode":"off"}}));
    assert!(result["error"].is_null(), "{result}");
    assert_eq!(result["result"]["rgba"], "11223344");
    let mut pixels: Vec<u8> = (0..64)
        .map(|i| ((i * 37 + (i / 4) * 11) % 256) as u8)
        .collect();
    let input_hex: String = pixels.iter().map(|byte| format!("{byte:02x}")).collect();
    disc_library::denoise_grain::process_rgba(
        4,
        4,
        &mut pixels,
        disc_library::denoise_grain::Mode::Remove,
    )
    .unwrap();
    let expected_hex: String = pixels.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_ne!(
        expected_hex, input_hex,
        "remove mode did not change the noisy picture"
    );
    let processed = server.request(json!({"jsonrpc":"2.0","id":4,"method":"denoise_grain.process","params":{"width":4,"height":4,"rgba":input_hex,"mode":"remove"}}));
    assert!(processed["error"].is_null(), "{processed}");
    assert_eq!(processed["result"]["rgba"], expected_hex);
    let invalid = server.request(json!({"jsonrpc":"2.0","id":3,"method":"denoise_grain.process","params":{"width":1,"height":1,"rgba":"bad","mode":"remove"}}));
    assert!(invalid["error"].is_object(), "{invalid}");
    let probe = server.call("accelerator.probe", json!({}));
    assert_ne!(probe["isError"], true, "{probe}");
}

#[test]
fn direct_rpc_catalog_color_planes_and_tile_determinism() {
    let data = data_dir();
    let input = data.join("color.ppm");
    let source = color_frame(&input, 260, 259);
    let server = Server::start(&data);
    let catalog = server.request(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    let tools = catalog["result"]["tools"].as_array().expect("tool catalog");
    for name in [
        "accelerator.probe",
        "accelerator.select",
        "accelerator.bench",
    ] {
        assert!(
            tools.iter().any(|entry| entry["name"] == name),
            "missing {name}"
        );
    }
    let probe = server.request(json!({"jsonrpc":"2.0","id":2,"method":"accelerator.probe"}));
    assert!(
        probe["error"].is_null(),
        "unexpected RPC error on accelerator.probe: {} (response: {probe})",
        probe["error"]
    );
    assert!(probe["result"]["requested"].is_string());
    let selected = server.request(json!({"jsonrpc":"2.0","id":3,"method":"accelerator.select","params":{"accelerator":"cpu","tile":32,"halo":2,"budget_ms":16.667}}));
    assert_eq!(selected["result"]["selected"], "cpu", "{selected}");
    let first_dir = data.join("first");
    let first = server.request(json!({"jsonrpc":"2.0","id":4,"method":"accelerator.bench","params":{"input":input,"out":first_dir,"scale":2}}));
    assert!(
        first["error"].is_null(),
        "unexpected RPC error: {} (response: {first})",
        first["error"]
    );
    let first_report = &first["result"];
    assert_eq!(first_report["backend"], "cpu");
    assert_eq!(
        (
            first_report["width"].as_u64(),
            first_report["height"].as_u64()
        ),
        (Some(520), Some(518))
    );
    assert_eq!(first_report["planes"].as_array().unwrap().len(), 3);
    let mut plane_tiles = 0u64;
    for (channel, plane) in first_report["planes"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(plane["channel"], channel);
        assert_eq!(plane["backend"], "cpu");
        let tiles = plane["tiles"].as_u64().unwrap();
        assert!(tiles > 1);
        assert_eq!(plane["cpu_tiles"], tiles);
        for device in ["npu_tiles", "gpu_tiles", "dsp_tiles"] {
            assert_eq!(plane[device], 0);
        }
        assert!(plane.get("p95_ms").is_some(), "missing p95: {plane}");
        assert!(
            plane["p95_ms"].is_null()
                || plane["p95_ms"]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && v >= 0.0)
        );
        plane_tiles += tiles;
    }
    assert_eq!(first_report["tiles"], plane_tiles);
    assert_eq!(first_report["cpu_tiles"], plane_tiles);
    check_frame(&first_dir.join("frame.ppm"), &source, 260, 259, 2);
    let original = fs::read(first_dir.join("frame.ppm")).unwrap();
    let invalid = server.request(json!({"jsonrpc":"2.0","id":5,"method":"accelerator.select","params":{"accelerator":"invalid","tile":32}}));
    assert!(invalid["error"].is_object(), "{invalid}");
    let after = server.request(json!({"jsonrpc":"2.0","id":6,"method":"accelerator.probe"}));
    assert_eq!(after["result"]["selected"], "cpu");
    assert_eq!(after["result"]["tile"], 32);
    assert_eq!(fs::read(first_dir.join("frame.ppm")).unwrap(), original);
    let changed = server.request(json!({"jsonrpc":"2.0","id":7,"method":"accelerator.select","params":{"accelerator":"cpu","tile":64,"halo":4}}));
    assert_eq!(changed["result"]["selected"], "cpu");
    let second_dir = data.join("second");
    let second = server.request(json!({"jsonrpc":"2.0","id":8,"method":"accelerator.bench","params":{"input":input,"out":second_dir,"scale":2}}));
    assert!(
        second["error"].is_null(),
        "unexpected RPC error on second bench: {} (response: {second})",
        second["error"]
    );
    assert_eq!(
        fs::read(second_dir.join("frame.ppm")).unwrap(),
        original,
        "tile choice changed deterministic output"
    );
    assert!(second["result"]["tiles"].as_u64().unwrap() < plane_tiles);
}

#[test]
fn unavailable_accelerators_use_identical_cpu_output() {
    let data = data_dir();
    let input = data.join("narrow.ppm");
    let source = color_frame(&input, 1, 4096);
    let mut expected = Vec::new();
    for mode in ["cpu", "npu", "gpu", "dsp", "auto"] {
        // Availability depends on installed drivers, not on the host architecture.
        let probe = Command::new(binary())
            .args(["--accelerator", mode, "--accel-probe"])
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .unwrap();
        assert!(probe.status.success());
        if serde_json::from_slice::<Value>(&probe.stdout).unwrap()["selected"] != "cpu" {
            // The hardware exercise below checks execution for these routes.
            continue;
        }
        let out = data.join(mode);
        let run = Command::new(binary())
            .args([
                "--accelerator",
                mode,
                "--accel-tile",
                "384",
                "--accel-halo",
                "2",
                "--accel-bench",
            ])
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .arg("--scale")
            .arg("1")
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let receipt: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(receipt["backend"], "cpu", "{mode}: {receipt}");
        assert_eq!(
            (receipt["width"].as_u64(), receipt["height"].as_u64()),
            (Some(1), Some(4096))
        );
        assert!(receipt["tiles"].as_u64().unwrap() > 3);
        assert_eq!(receipt["cpu_tiles"], receipt["tiles"]);
        let bytes = fs::read(out.join("frame.ppm")).unwrap();
        if mode == "cpu" {
            expected = bytes.clone();
            check_frame(&out.join("frame.ppm"), &source, 1, 4096, 1);
        } else {
            assert_eq!(bytes, expected, "{mode} changed CPU fallback output");
        }
    }
}

#[test]
fn oversized_tile_duplicate_flag_and_output_collision() {
    let data = data_dir();
    let input = data.join("small.ppm");
    let source = color_frame(&input, 23, 17);
    let out = data.join("out");
    let args = [
        "--accelerator",
        "cpu",
        "--accel-tile",
        "384",
        "--accel-bench",
    ];
    let first = Command::new(binary())
        .args(args)
        .arg(&input)
        .arg("--out")
        .arg(&out)
        .arg("--scale")
        .arg("1")
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let receipt: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(receipt["backend"], "cpu");
    assert_eq!(receipt["tiles"], 3);
    check_frame(&out.join("frame.ppm"), &source, 23, 17, 1);
    let original = fs::read(out.join("frame.ppm")).unwrap();
    let collision = Command::new(binary())
        .args(args)
        .arg(&input)
        .arg("--out")
        .arg(&out)
        .arg("--scale")
        .arg("1")
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .unwrap();
    assert!(!collision.status.success());
    assert_eq!(fs::read(out.join("frame.ppm")).unwrap(), original);
    let duplicate = Command::new(binary())
        .args(["--accelerator", "cpu", "--accelerator", "--accel-probe"])
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .unwrap();
    assert!(
        !duplicate.status.success(),
        "trailing accelerator flag was accepted"
    );
    assert_eq!(fs::read(out.join("frame.ppm")).unwrap(), original);
}

#[test]
fn host_probe_and_execution_receipts_are_truthful() {
    let data = data_dir();
    let input = data.join("channels.ppm");
    let source = color_frame(&input, 35, 29);
    for mode in ["npu", "gpu", "dsp"] {
        let probe = Command::new(binary())
            .args([
                "--accelerator",
                mode,
                "--accel-tile",
                "16",
                "--accel-halo",
                "2",
                "--accel-probe",
            ])
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .unwrap();
        assert!(
            probe.status.success(),
            "{mode} probe: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let probe: Value = serde_json::from_slice(&probe.stdout).unwrap();
        assert_eq!(probe["requested"], mode);
        assert_eq!(probe["active_backend"], "none");
        assert_eq!(probe["device_tile_count"], 0);
        assert_eq!(probe["cpu_tile_count"], 0);
        let selected = probe["selected"].as_str().expect("selected backend");
        assert!(matches!(selected, "cpu" | "npu" | "gpu" | "dsp"));
        for scale in [1, 2] {
            let out = data.join(format!("{mode}-{scale}"));
            let run = Command::new(binary())
                .args([
                    "--accelerator",
                    mode,
                    "--accel-tile",
                    "16",
                    "--accel-halo",
                    "2",
                    "--accel-bench",
                ])
                .arg(&input)
                .arg("--out")
                .arg(&out)
                .arg("--scale")
                .arg(scale.to_string())
                .env("DISC_LIBRARY_DATA", &data)
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{mode} scale {scale}: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            let receipt: Value = serde_json::from_slice(&run.stdout).unwrap();
            assert_eq!(receipt["width"], 35 * scale);
            assert_eq!(receipt["height"], 29 * scale);
            assert!(receipt["elapsed_us"].as_u64().is_some(), "{receipt}");
            let tiles = receipt["tiles"].as_u64().expect("tile count");
            assert!(tiles > 0);
            let used = ["npu_tiles", "gpu_tiles", "cpu_tiles", "dsp_tiles"]
                .map(|key| receipt[key].as_u64().expect("device tile count"));
            assert_eq!(used.iter().sum::<u64>(), tiles, "{receipt}");
            assert_eq!(receipt["device_tile_count"], used[0] + used[1] + used[3]);
            assert_eq!(receipt["cpu_tile_count"], used[2]);
            let backend = receipt["backend"].as_str().expect("actual backend");
            assert_eq!(receipt["active_backend"], backend);
            if selected == mode {
                let index = match mode {
                    "npu" => 0,
                    "gpu" => 1,
                    "dsp" => 3,
                    _ => unreachable!(),
                };
                assert!(used[index] > 0, "probed {mode} never executed: {receipt}");
            }
            assert!(
                receipt["p95_frame_elapsed_ms"]
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value >= 0.0),
                "invalid frame latency: {receipt}"
            );
            match backend {
                "npu" => assert!(used[0] > 0),
                "gpu" => assert!(used[1] > 0),
                "cpu" => assert!(used[2] > 0),
                "dsp" => assert!(used[3] > 0),
                "mixed" => assert!(used.iter().filter(|count| **count > 0).count() > 1),
                _ => panic!("unknown backend: {receipt}"),
            }
            if selected == "cpu" {
                assert_eq!(
                    backend, "cpu",
                    "unavailable {mode} claimed device use: {receipt}"
                );
                assert_eq!(used, [0, 0, tiles, 0]);
            } else if backend != selected {
                assert!(
                    receipt["fallback_errors"]
                        .as_array()
                        .is_some_and(|errors| !errors.is_empty()),
                    "changed backend without a dispatch failure: {receipt}"
                );
            }
            assert_eq!(receipt["planes"].as_array().unwrap().len(), 3);
            for plane in receipt["planes"].as_array().unwrap() {
                assert!(plane["elapsed_us"].as_u64().is_some());
                assert!(plane.get("p95_ms").is_some());
                if used[0] == 0 {
                    assert!(
                        plane["p95_ms"].is_null(),
                        "NPU timing claimed without NPU execution: {plane}"
                    );
                }
            }
            assert!(receipt.get("p95_ms").is_some());
            if used[0] == 0 {
                assert!(receipt["p95_ms"].is_null(), "{receipt}");
            }
            let operators = receipt["device_operators"].as_array().unwrap();
            assert_eq!(operators.len() as u64, used[0] + used[1] + used[3]);
            check_samples(
                &out.join("frame.ppm"),
                &source,
                35,
                29,
                scale,
                backend != "cpu",
            );
        }
    }
}

#[test]
fn larger_scales_match_across_cli_and_rpc_with_exact_receipts() {
    let data = data_dir();
    let input = data.join("color.ppm");
    color_frame(&input, 13, 9);
    let server = Server::start(&data);
    let select = server.call(
        "accelerator.select",
        json!({"accelerator":"npu","tile":5,"halo":0}),
    );
    assert_ne!(select["isError"], true, "{select}");
    for scale in [3, 4, 7] {
        let cli_dir = data.join(format!("cli-{scale}"));
        let rpc_dir = data.join(format!("rpc-{scale}"));
        let run = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--accelerator",
                "cpu",
                "--accel-tile",
                "192",
                "--accel-bench",
            ])
            .arg(&input)
            .arg("--out")
            .arg(&cli_dir)
            .arg("--scale")
            .arg(scale.to_string())
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let cli: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(cli["cpu_tile_count"], 3);
        let rpc = server.request(json!({"jsonrpc":"2.0","id":1,"method":"accelerator.bench",
            "params":{"input":input,"out":rpc_dir,"scale":scale}}));
        assert!(rpc["error"].is_null(), "{rpc}");
        let receipt = &rpc["result"];
        assert_eq!(receipt["active_backend"], "cpu");
        assert_eq!(receipt["tiles"], 3 * 3 * 2);
        assert_eq!(receipt["cpu_tile_count"], receipt["tiles"]);
        assert_eq!(receipt["device_tile_count"], 0);
        assert!(receipt["fallback_reason"]
            .as_str()
            .unwrap()
            .contains(&scale.to_string()));
        assert_eq!(receipt["device_operators"], json!([]));
        let probe = server.call("accelerator.probe", json!({}));
        for key in [
            "cpu_tile_count",
            "device_tile_count",
            "tiles",
            "cpu_tiles",
            "gpu_tiles",
            "npu_tiles",
            "dsp_tiles",
            "active_backend",
            "fallback_reason",
            "device_operators",
        ] {
            assert_eq!(probe["structuredContent"][key], receipt[key], "{key}");
        }
        let output = ppm(&rpc_dir.join("frame.ppm"));
        assert_eq!((output.0, output.1), (13 * scale, 9 * scale));
        assert_eq!(output, ppm(&cli_dir.join("frame.ppm")));
        assert!(output.2.windows(2).any(|pair| pair[0] != pair[1]));
    }
    for scale in [0, usize::MAX] {
        let bad = server.call(
            "accelerator.bench",
            json!({"input":input,"out":data.join("bad"),"scale":scale}),
        );
        assert_eq!(bad["isError"], true, "{bad}");
        assert!(!data.join("bad/frame.ppm").exists());
    }
    assert_eq!(
        server.call("accelerator.probe", json!({}))["structuredContent"]["tiles"],
        18
    );
}

#[test]
fn bad_stored_values_survive_unrelated_writes_and_can_be_repaired() {
    let data = data_dir();
    let cli = |flag: &str, value: &str| {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args([flag, value])
            .output()
            .unwrap()
    };
    let set = |pair: &str| {
        let run = cli("--settings-set", pair);
        assert!(
            run.status.success(),
            "{pair}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    };
    set("accelerator_tile=192");
    let path = data.join("settings");
    let mut saved = fs::read_to_string(&path).unwrap();
    saved = saved.replace("adv.accelerator_tile=192", "adv.accelerator_tile=broken");
    saved.push_str(
        "adv.accelerator_budget_ms=NaN\nadv.accelerator_halo=-4\nadv.denoise_grain_mode=missing\n",
    );
    fs::write(&path, &saved).unwrap();
    let bad = cli("--settings-get", "accelerator_tile");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("adv.accelerator_tile"));
    set("accelerator=cpu");
    let status = cli("--render-queue", "status");
    assert!(!status.status.success());
    assert!(String::from_utf8_lossy(&status.stderr).contains("id is required"));
    let run = cli("--render-queue", "run");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&run.stdout).unwrap()["jobs"],
        json!([])
    );
    assert!(cli("--settings-get", "accelerator").status.success());
    assert!(cli("--settings-get", "render.workers").status.success());
    let studio = data.join("studio.json");
    let before = fs::read(&studio).ok();
    for invalid in ["NaN", "inf", "-inf"] {
        let result = cli(
            "--settings-set",
            &format!("cap.basic.min_area_fraction={invalid}"),
        );
        assert!(!result.status.success());
        assert_eq!(fs::read(&studio).ok(), before);
    }
    let after = fs::read_to_string(&path).unwrap();
    for row in saved.lines().filter(|line| line.starts_with("adv.")) {
        assert!(after.lines().any(|line| line == row), "{row}");
    }
    for (key, value) in [
        ("accelerator_tile", "192"),
        ("accelerator_budget_ms", "7.5"),
        ("accelerator_halo", "0"),
        ("denoise_grain.mode", "preserve"),
    ] {
        let bad = cli("--settings-get", key);
        assert!(!bad.status.success(), "{key}");
        assert!(String::from_utf8_lossy(&bad.stderr).contains(&key.replace('.', "_")));
        set(&format!("{key}={value}"));
    }
    let fixed = cli("--settings-get", "accelerator_tile");
    assert!(fixed.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&fixed.stdout).unwrap()["value"],
        192
    );
}

#[test]
fn rpc_device_schema_matches_measured_inventory() {
    let data = data_dir();
    let server = Server::start(&data);
    let probe = server.call("accelerator.probe", json!({}));
    let devices = probe["structuredContent"]["devices"].as_array().unwrap();
    assert!(devices
        .iter()
        .any(|d| d["backend"] == "cpu" && d["available"] == true));
    for d in devices {
        assert!(d["id"].is_string() && d["backend"].is_string());
        for key in ["dedicated_bytes", "shared_bytes"] {
            assert!(d
                .get(key)
                .is_some_and(|value| value.is_null() || value.is_u64()));
        }
    }
    let ids: Vec<_> = devices
        .iter()
        .filter(|d| d["available"] == true)
        .map(|d| &d["id"])
        .collect();
    let catalog = server.request(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    for name in ["set_configuration", "start_conversion", "request_upscale"] {
        let tool = catalog["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == name)
            .unwrap();
        assert_eq!(
            tool["inputSchema"]["properties"]["device"]["enum"],
            json!(ids)
        );
    }
    assert_eq!(
        server.call("set_configuration", json!({"device":"absent"}))["isError"],
        true
    );
    assert_eq!(
        server.call("get_configuration", json!({}))["structuredContent"]["devices"],
        json!(devices)
    );
    let before = server.call("get_configuration", json!({}))["structuredContent"].clone();
    for id in ["gpu:unavailable-device", "npu:unavailable-device"] {
        let rejected = server.call("set_configuration", json!({"device":id}));
        assert_eq!(rejected["isError"], true, "{rejected}");
        let after = server.call("get_configuration", json!({}));
        assert_eq!(after["structuredContent"]["device"], before["device"]);
    }
}

#[test]
fn auto_backend_reports_actual_tiles_and_preserves_pixels() {
    let data = data_dir();
    let input = data.join("source.ppm");
    let pixels = color_frame(&input, 39, 27);
    let server = Server::start(&data);
    let selected = server.call(
        "accelerator.select",
        json!({"accelerator":"auto","tile":16,"halo":2}),
    );
    assert_ne!(selected["isError"], true, "{selected}");
    let output = data.join("auto");
    let result = server.call(
        "accelerator.bench",
        json!({"input":input,"out":output,"scale":2}),
    );
    assert_ne!(result["isError"], true, "{result}");
    let report = &result["structuredContent"];
    assert_eq!(report["requested"], "auto");
    let tiles = report["tiles"].as_u64().unwrap();
    let cpu = report["cpu_tiles"].as_u64().unwrap();
    let operators = report["device_operators"].as_array().unwrap();
    assert_eq!(tiles, cpu + operators.len() as u64);
    assert_eq!(report["device_tile_count"], operators.len());
    for class in ["gpu", "npu", "dsp"] {
        assert_eq!(
            report[format!("{class}_tiles")],
            operators.iter().filter(|op| op["backend"] == class).count()
        );
    }
    check_frame(&output.join("frame.ppm"), &pixels, 39, 27, 2);
}

#[test]
fn backend_overrides_are_scoped_and_report_measured_output() {
    let data = data_dir();
    let input = data.join("picture.ppm");
    color_frame(&input, 37, 23);
    let server = Server::start(&data);
    let selected = server.call(
        "accelerator.select",
        json!({"accelerator":"cpu","tile":16,"halo":2}),
    );
    assert_eq!(selected["structuredContent"]["requested"], "cpu");
    let inventory = server.call("accelerator.probe", json!({}))["structuredContent"]["devices"]
        .as_array()
        .cloned()
        .unwrap();
    let invalid = server.request(json!({"jsonrpc":"2.0","id":1,"method":"accelerator.bench",
        "params":{"backend":"invalid","input":input,"out":data.join("invalid")}}));
    assert!(invalid["error"].is_object(), "{invalid}");
    assert!(!data.join("invalid/frame.ppm").exists());
    let cli = |mode: &str, out: &Path, scale: usize| {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .arg("--accel-bench")
            .arg(&input)
            .args(["--backend", mode, "--out"])
            .arg(out)
            .arg("--scale")
            .arg(scale.to_string())
            .output()
            .unwrap()
    };
    let cli_probe = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--accel-probe", "--backend", "cpu"])
        .output()
        .unwrap();
    assert!(
        cli_probe.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_probe.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&cli_probe.stdout).unwrap()["requested"],
        "cpu"
    );
    assert!(!cli("invalid", &data.join("bad"), 1).status.success());
    let conflict = server.request(json!({"jsonrpc":"2.0","id":3,"method":"accelerator.bench",
        "params":{"input":input,"out":data.join("conflict"),"backend":"cpu","accelerator":"gpu"}}));
    assert!(conflict["error"].is_object(), "{conflict}");
    let alias = server.request(json!({"jsonrpc":"2.0","id":4,"method":"accelerator.bench",
        "params":{"input":input,"out":data.join("alias"),"accelerator":"cpu"}}));
    assert!(alias["error"].is_null(), "{alias}");
    assert_eq!(alias["result"]["requested"], "cpu");
    for scale in [1, 2] {
        let cpu_dir = data.join(format!("reference-{scale}"));
        let cpu = cli("cpu", &cpu_dir, scale);
        assert!(
            cpu.status.success(),
            "{}",
            String::from_utf8_lossy(&cpu.stderr)
        );
        let (_, _, expected) = ppm(&cpu_dir.join("frame.ppm"));
        for mode in ["gpu", "npu", "dsp"] {
            let cli_dir = data.join(format!("cli-{mode}-{scale}"));
            let output = cli(mode, &cli_dir, scale);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
            let rpc_dir = data.join(format!("rpc-{mode}-{scale}"));
            let rpc = server.request(json!({"jsonrpc":"2.0","id":2,"method":"accelerator.bench",
                "params":{"input":input,"out":rpc_dir,"scale":scale,"backend":mode}}));
            assert!(rpc["error"].is_null(), "{rpc}");
            for (report, dir) in [(&receipt, cli_dir), (&rpc["result"], rpc_dir)] {
                assert_eq!(report["requested"], mode, "{report}");
                assert_eq!(report["within_tolerance"], true, "{report}");
                assert!(
                    report["max_pixel_error"]
                        .as_u64()
                        .is_some_and(|error| error <= 1),
                    "{report}"
                );
                let mse = report["mse"].as_f64().unwrap();
                assert!(mse >= 0.0 && mse <= 1.0, "{report}");
                assert!(
                    if mse == 0.0 {
                        report["psnr_db"].is_null()
                    } else {
                        report["psnr_db"].as_f64().is_some_and(|psnr| psnr >= 48.0)
                    },
                    "{report}"
                );
                let operators = report["device_operators"].as_array().unwrap();
                let total = report["cpu_tiles"].as_u64().unwrap() + operators.len() as u64;
                assert_eq!(report["tiles"], total);
                assert_eq!(report["device_tile_count"], operators.len());
                for class in ["gpu", "npu", "dsp"] {
                    assert_eq!(
                        report[format!("{class}_tiles")],
                        operators.iter().filter(|op| op["backend"] == class).count()
                    );
                }
                if report[format!("{mode}_tiles")] == 0 {
                    assert!(
                        report["fallback_reason"]
                            .as_str()
                            .is_some_and(|reason| !reason.is_empty()),
                        "{report}"
                    );
                }
                for op in operators {
                    if let Some(id) = op["device_id"].as_str() {
                        assert!(
                            inventory
                                .iter()
                                .any(|device| device["id"] == id && device["available"] == true),
                            "{op}"
                        );
                    } else {
                        assert_eq!(op["backend"], "gpu", "{op}");
                        assert!(!cfg!(windows), "{op}");
                        assert!(
                            inventory
                                .iter()
                                .filter(|device| device["backend"] == "gpu"
                                    && device["available"] == true)
                                .count()
                                > 1,
                            "{op}"
                        );
                    }
                    assert!(
                        op["max_pixel_error"]
                            .as_u64()
                            .is_some_and(|error| error <= 1),
                        "{op}"
                    );
                    assert!(
                        op["elapsed_us"]
                            .as_f64()
                            .is_some_and(|elapsed| elapsed.is_finite() && elapsed >= 0.0),
                        "{op}"
                    );
                    if op["backend"] == "npu" {
                        assert_eq!(op["api"], "NPU", "{op}");
                        assert_eq!(
                            op["operators"],
                            if scale == 1 {
                                json!(["Conv2d"])
                            } else {
                                json!(["Conv2d", "DepthToSpace"])
                            },
                            "{op}"
                        );
                    } else if op["backend"] == "gpu" && cfg!(windows) {
                        assert_eq!(op["api"], "GPU", "{op}");
                    }
                }
                let (width, height, actual) = ppm(&dir.join("frame.ppm"));
                assert_eq!((width, height), (37 * scale, 23 * scale));
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.abs_diff(*b) <= 1),
                    "{report}"
                );
            }
        }
    }
    assert_eq!(
        server.call("accelerator.probe", json!({}))["structuredContent"]["requested"],
        "cpu"
    );
}

#[test]
fn qnn_log_level_defaults_to_error_unless_verbose_env_is_set() {
    use disc_os_ffi::compute::{
        qnn_log_level, qnn_log_level_for, QNN_LOG_ENV, QNN_LOG_LEVEL_ERROR, QNN_LOG_LEVEL_VERBOSE,
    };
    if std::env::var_os("DISC_QNN_LOG_LEVEL_CHILD").is_some() {
        println!("QNN_LEVEL={}", qnn_log_level());
        return;
    }

    assert_eq!(QNN_LOG_ENV, "DISC_LIBRARY_QNN_LOG");
    assert_eq!(QNN_LOG_LEVEL_ERROR, 1);
    assert_eq!(QNN_LOG_LEVEL_VERBOSE, 4);
    assert_eq!(qnn_log_level_for(None), QNN_LOG_LEVEL_ERROR);
    for value in ["", "error", "warn", "info", "debug", "1", "false"] {
        assert_eq!(
            qnn_log_level_for(Some(value)),
            QNN_LOG_LEVEL_ERROR,
            "non-verbose value {value:?} must stay at ERROR"
        );
    }
    for value in ["verbose", "VERBOSE", " verbose "] {
        assert_eq!(
            qnn_log_level_for(Some(value)),
            QNN_LOG_LEVEL_VERBOSE,
            "explicit opt-in {value:?} must select VERBOSE"
        );
    }

    // Verify live process-env resolution in isolated child processes so
    // parallel tests never race on process environment variables.
    let exe = std::env::current_exe().unwrap();
    let probe_child_level = |env_val: Option<&str>| -> u32 {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "qnn_log_level_defaults_to_error_unless_verbose_env_is_set",
            "--nocapture",
        ])
        .env("DISC_QNN_LOG_LEVEL_CHILD", "1");
        match env_val {
            Some(v) => {
                cmd.env(QNN_LOG_ENV, v);
            }
            None => {
                cmd.env_remove(QNN_LOG_ENV);
            }
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .find_map(|line| line.strip_prefix("QNN_LEVEL="))
            .expect("child reported QNN_LEVEL")
            .trim()
            .parse::<u32>()
            .unwrap()
    };

    assert_eq!(probe_child_level(None), QNN_LOG_LEVEL_ERROR);
    assert_eq!(probe_child_level(Some("info")), QNN_LOG_LEVEL_ERROR);
    assert_eq!(probe_child_level(Some("verbose")), QNN_LOG_LEVEL_VERBOSE);

    // Default --accel-probe must emit clean JSON on stdout and must never emit
    // verbose QNN trace lines on stderr when DISC_LIBRARY_QNN_LOG is unset.
    let data = data_dir();
    let probe = Command::new(binary())
        .args(["--accel-probe"])
        .env("DISC_LIBRARY_DATA", &data)
        .env_remove(QNN_LOG_ENV)
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let parsed: Value =
        serde_json::from_slice(&probe.stdout).expect("--accel-probe stdout must remain clean JSON");
    assert!(parsed["selected"].is_string(), "{parsed}");
    let stderr = String::from_utf8_lossy(&probe.stderr);
    assert!(
        !stderr.contains("[qnn level=4")
            && !stderr.contains("[qnn level=3")
            && !stderr.contains("[qnn level=2"),
        "default probe emitted non-error QNN logs to stderr: {stderr}"
    );
}

#[test]
fn piped_stderr_child_producing_over_92kb_diagnostics_does_not_deadlock() {
    use disc_os_ffi::compute::QNN_LOG_ENV;
    const TARGET_BYTES: usize = 128 * 1024;
    if std::env::var_os("DISC_STDERR_FLOOD_CHILD").is_some() {
        let mut stdout = std::io::stdout();
        writeln!(stdout, "FLOOD_READY").unwrap();
        stdout.flush().unwrap();
        let mut stderr = std::io::stderr();
        let mut written = 0usize;
        let mut index = 0u64;
        while written < TARGET_BYTES {
            let line = format!(
                "[qnn level=4 ts={index}] HtpGraph diagnostic trace payload seq={index:06} status=ok\n"
            );
            stderr.write_all(line.as_bytes()).unwrap();
            written += line.len();
            index += 1;
        }
        stderr.flush().unwrap();
        writeln!(
            stdout,
            "FLOOD_JSON={}",
            json!({"ok": true, "bytes_emitted": written, "lines": index})
        )
        .unwrap();
        stdout.flush().unwrap();
        return;
    }

    // 1. Prove that a piped-stderr child writing >128 KB (>92 KB real Hexagon
    //    HTP verbose volume, >64 KB Linux pipe buffer, and >32x Windows's 4 KB
    //    pipe buffer) completes without deadlocking when drained by `drain_pipe`,
    //    while keeping stdout free of diagnostic log pollution.
    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(&exe)
        .args([
            "--exact",
            "piped_stderr_child_producing_over_92kb_diagnostics_does_not_deadlock",
            "--nocapture",
        ])
        .env("DISC_STDERR_FLOOD_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr_drain = drain_pipe(child.stderr.take().unwrap());
    let stdout_drain = drain_pipe(child.stdout.take().unwrap());

    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("piped-stderr child deadlocked after writing >128 KB of diagnostics");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success(), "flood child exited with {status}");
    let stdout_bytes = stdout_drain.join().unwrap();
    let stderr_bytes = stderr_drain.join().unwrap();
    let stdout_text = String::from_utf8(stdout_bytes).unwrap();
    let stderr_text = String::from_utf8(stderr_bytes).unwrap();

    assert!(
        !stdout_text.contains("[qnn level="),
        "QNN diagnostics polluted stdout: {stdout_text}"
    );
    let json_line = stdout_text
        .lines()
        .find_map(|line| line.strip_prefix("FLOOD_JSON="))
        .expect("flood child wrote clean JSON payload to stdout");
    let receipt: Value = serde_json::from_str(json_line).unwrap();
    assert_eq!(receipt["ok"], true);
    let emitted = receipt["bytes_emitted"].as_u64().unwrap() as usize;
    assert!(
        emitted >= TARGET_BYTES,
        "emitted {emitted} < {TARGET_BYTES}"
    );
    assert!(
        stderr_text.len() >= TARGET_BYTES,
        "drained stderr {} < {TARGET_BYTES}",
        stderr_text.len()
    );
    assert!(
        stderr_text
            .lines()
            .filter(|line| line.starts_with("[qnn level=4 "))
            .count()
            == receipt["lines"].as_u64().unwrap() as usize
    );

    // 2. Prove the real `--serve` RPC server answers `accelerator.probe` and
    //    `accelerator.bench` without deadlocking even when `DISC_LIBRARY_QNN_LOG=verbose`
    //    is explicitly enabled.
    let data = data_dir();
    let input = data.join("verbose.ppm");
    color_frame(&input, 35, 29);
    let server = Server::start_with_env(&data, &[(QNN_LOG_ENV, "verbose")], &[]);
    let probe = server.call("accelerator.probe", json!({}));
    assert_ne!(probe["isError"], true, "{probe}");
    assert!(
        probe["structuredContent"]["selected"].is_string(),
        "{probe}"
    );
    let out = data.join("verbose-out");
    let bench = server.call(
        "accelerator.bench",
        json!({"input": input, "out": out, "scale": 1}),
    );
    assert_ne!(bench["isError"], true, "{bench}");
    assert_eq!(bench["structuredContent"]["width"], 35);
    assert_eq!(bench["structuredContent"]["height"], 29);
    let _drained_verbose_stderr = server.stop_and_collect_stderr();
}

#[test]
fn stdout_silence_guard_suppresses_output_restores_on_error_and_panic_and_honors_verbose_bypass() {
    use disc_os_ffi::compute::{qnn_stdout_silence_for, StdoutSilence, QNN_LOG_ENV};

    if std::env::var_os("DISC_ACCEL_STDOUT_SILENCE_CHILD").is_some() {
        let mut out = std::io::stdout();
        // Normal scope
        {
            let _silence = StdoutSilence::enter();
            writeln!(out, "Starting stage: Graph Preparation Initializing").unwrap();
            writeln!(out, "====== DDR bandwidth summary ======").unwrap();
            out.flush().unwrap();
        }
        // Error return scope
        let err_res: Result<(), &'static str> = (|| {
            let _silence = StdoutSilence::enter();
            writeln!(std::io::stdout(), "GUARDED_ERR_STDOUT").unwrap();
            std::io::stdout().flush().unwrap();
            Err("simulated error")
        })();
        assert!(err_res.is_err());
        // Panic unwind scope
        let panic_res = std::panic::catch_unwind(|| {
            let _silence = StdoutSilence::enter();
            writeln!(std::io::stdout(), "GUARDED_PANIC_STDOUT").unwrap();
            std::io::stdout().flush().unwrap();
            panic!("simulated panic");
        });
        assert!(panic_res.is_err());

        // Restored JSON output after all three guarded scopes
        writeln!(
            out,
            "{}",
            json!({"restored": true, "err_handled": true, "panic_handled": true})
        )
        .unwrap();
        out.flush().unwrap();
        return;
    }

    assert!(qnn_stdout_silence_for(None));
    assert!(qnn_stdout_silence_for(Some("error")));
    assert!(!qnn_stdout_silence_for(Some("verbose")));
    assert!(!qnn_stdout_silence_for(Some(" VERBOSE ")));

    let exe = std::env::current_exe().unwrap();
    let run_child = |env_val: Option<&str>| -> Vec<u8> {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "stdout_silence_guard_suppresses_output_restores_on_error_and_panic_and_honors_verbose_bypass",
            "--nocapture",
        ])
        .env("DISC_ACCEL_STDOUT_SILENCE_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        match env_val {
            Some(v) => {
                cmd.env(QNN_LOG_ENV, v);
            }
            None => {
                cmd.env_remove(QNN_LOG_ENV);
            }
        }
        let mut child = cmd.spawn().unwrap();
        let stderr_drain = drain_pipe(child.stderr.take().unwrap());
        let stdout_drain = drain_pipe(child.stdout.take().unwrap());
        let status = child.wait().unwrap();
        let stderr_bytes = stderr_drain.join().unwrap();
        assert!(
            status.success(),
            "child failed for {env_val:?}: {}",
            String::from_utf8_lossy(&stderr_bytes)
        );
        stdout_drain.join().unwrap()
    };

    // Default (unset) and non-verbose: captured stdout must contain ONLY the
    // post-guard JSON payload and zero stage-trace text (ignoring cargo's own
    // test harness banner when filtered out or parsing the JSON line).
    for env_val in [None, Some("error")] {
        let raw = run_child(env_val);
        let text = String::from_utf8(raw).unwrap();
        assert!(
            !text.contains("Starting stage:")
                && !text.contains("DDR bandwidth summary")
                && !text.contains("GUARDED_ERR_STDOUT")
                && !text.contains("GUARDED_PANIC_STDOUT"),
            "guarded stdout leaked for {env_val:?}: {text:?}"
        );
        let json_line = text
            .lines()
            .find(|line| line.trim_start().starts_with('{'))
            .expect("restored post-guard JSON line present");
        let parsed: Value = serde_json::from_str(json_line).unwrap();
        assert_eq!(parsed["restored"], true);
        assert_eq!(parsed["err_handled"], true);
        assert_eq!(parsed["panic_handled"], true);
    }

    // Opt-in DISC_LIBRARY_QNN_LOG=verbose: guard is bypassed so stage trace
    // output remains visible on stdout.
    let verbose_raw = run_child(Some("verbose"));
    let verbose_text = String::from_utf8(verbose_raw).unwrap();
    assert!(
        verbose_text.contains("Starting stage: Graph Preparation Initializing")
            && verbose_text.contains("====== DDR bandwidth summary ======"),
        "verbose opt-in failed to bypass stdout silence: {verbose_text:?}"
    );
}

#[test]
fn accel_probe_emits_strictly_valid_json_on_stdout() {
    use disc_os_ffi::compute::QNN_LOG_ENV;
    let data = data_dir();
    for args in [
        &["--accel-probe"][..],
        &["--accelerator", "auto", "--accel-probe"][..],
        &["--accelerator", "npu", "--accel-probe"][..],
        &["--accelerator", "gpu", "--accel-probe"][..],
        &["--accelerator", "cpu", "--accel-probe"][..],
        &["--accelerator", "dsp", "--accel-probe"][..],
    ] {
        let mut child = Command::new(binary())
            .args(args)
            .env("DISC_LIBRARY_DATA", &data)
            .env_remove(QNN_LOG_ENV)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr_drain = drain_pipe(child.stderr.take().unwrap());
        let stdout_drain = drain_pipe(child.stdout.take().unwrap());
        let status = child.wait().unwrap();
        let stderr_bytes = stderr_drain.join().unwrap();
        let stdout_bytes = stdout_drain.join().unwrap();
        assert!(
            status.success(),
            "args={args:?} exited {status}: {}",
            String::from_utf8_lossy(&stderr_bytes)
        );
        let stdout_trimmed = std::str::from_utf8(&stdout_bytes)
            .expect("--accel-probe stdout must be valid UTF-8")
            .trim();
        assert!(
            stdout_trimmed.starts_with('{') && stdout_trimmed.ends_with('}'),
            "args={args:?} emitted non-JSON framing on stdout: {stdout_trimmed:?}"
        );
        let parsed: Value = serde_json::from_slice(&stdout_bytes).unwrap_or_else(|err| {
            panic!(
                "args={args:?} emitted invalid JSON on stdout ({err}): {}",
                String::from_utf8_lossy(&stdout_bytes)
            )
        });
        assert!(parsed.is_object(), "args={args:?}: {parsed}");
        assert!(parsed["requested"].is_string(), "args={args:?}: {parsed}");
        assert!(parsed["selected"].is_string(), "args={args:?}: {parsed}");
        assert!(parsed["devices"].is_array(), "args={args:?}: {parsed}");
    }
}

#[test]
fn enc_device_honors_discovered_devices_and_rejects_unavailable_across_cli_and_serve() {
    let data = data_dir();
    let server = Server::start(&data);

    let probe = server.call("accelerator.probe", json!({}));
    assert_ne!(probe["isError"], true, "{probe}");
    let devices = probe["structuredContent"]["devices"]
        .as_array()
        .expect("discovered devices array")
        .clone();
    let available_ids: Vec<String> = devices
        .iter()
        .filter(|d| d["available"] == true)
        .filter_map(|d| d["id"].as_str().map(str::to_owned))
        .collect();
    assert!(available_ids.iter().any(|id| id == "cpu"));

    let run_cli = |args: &[&str]| {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args(args)
            .output()
            .unwrap()
    };

    // 1. Default enc.device is cpu across CLI and --serve JSON-RPC.
    let get_default = run_cli(&["--settings-get", "enc.device"]);
    assert!(
        get_default.status.success(),
        "{}",
        String::from_utf8_lossy(&get_default.stderr)
    );
    let parsed_default: Value = serde_json::from_slice(&get_default.stdout).unwrap();
    assert_eq!(parsed_default["value"], "cpu");

    let rpc_default = server.request(json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "settings.get",
        "params": {"key": "enc.device"}
    }));
    assert!(rpc_default["error"].is_null(), "{rpc_default}");
    assert_eq!(rpc_default["result"]["value"], "cpu");

    // 2. Every dynamically discovered available device (cpu, plus any discovered NPU/GPU/DSP)
    //    and "auto" are accepted by CLI --settings-set and reflected identically across
    //    --settings-get, --serve settings.get, and --serve get_configuration.
    let mut candidates = vec!["auto".to_owned()];
    candidates.extend(available_ids.iter().cloned());
    for id in &candidates {
        let set_out = run_cli(&["--settings-set", &format!("enc.device={id}")]);
        assert!(
            set_out.status.success(),
            "CLI --settings-set enc.device={id} failed: {}",
            String::from_utf8_lossy(&set_out.stderr)
        );
        let set_json: Value = serde_json::from_slice(&set_out.stdout).unwrap();
        assert_eq!(set_json["value"], json!(id));

        let get_out = run_cli(&["--settings-get", "enc.device"]);
        assert!(get_out.status.success());
        let get_json: Value = serde_json::from_slice(&get_out.stdout).unwrap();
        assert_eq!(get_json["value"], json!(id));

        let rpc_get = server.request(json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "settings.get",
            "params": {"key": "enc.device"}
        }));
        assert!(rpc_get["error"].is_null(), "{rpc_get}");
        assert_eq!(rpc_get["result"]["value"], json!(id));

        let cfg = server.call("get_configuration", json!({}));
        assert_ne!(cfg["isError"], true, "{cfg}");
        assert_eq!(cfg["structuredContent"]["device"], json!(id));
    }

    // 3. --serve JSON-RPC settings.set also accepts discovered devices and "auto",
    //    persisting consistently back to CLI --settings-get and get_configuration.
    let target = available_ids
        .iter()
        .find(|id| id.as_str() != "cpu")
        .cloned()
        .unwrap_or_else(|| "auto".to_owned());
    let rpc_set = server.request(json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "settings.set",
        "params": {"key": "enc.device", "value": &target}
    }));
    assert!(rpc_set["error"].is_null(), "{rpc_set}");
    assert_eq!(rpc_set["result"]["value"], json!(target));

    let cli_after = run_cli(&["--settings-get", "enc.device"]);
    assert!(cli_after.status.success());
    let cli_after_json: Value = serde_json::from_slice(&cli_after.stdout).unwrap();
    assert_eq!(cli_after_json["value"], json!(target));

    // 4. Unknown and unavailable explicit device ids are strictly rejected on both
    //    CLI --settings-set and --serve settings.set without mutating the saved value.
    for invalid in [
        "npu:unavailable-device",
        "gpu:unavailable-device",
        "vulkan:unavailable-device",
        "directml:unavailable-device",
        "cuda:999",
        "bogus",
    ] {
        let bad_cli = run_cli(&["--settings-set", &format!("enc.device={invalid}")]);
        assert!(
            !bad_cli.status.success(),
            "CLI --settings-set enc.device={invalid} unexpectedly succeeded"
        );
        let err_text = String::from_utf8_lossy(&bad_cli.stderr);
        assert!(
            err_text.contains("unavailable") || err_text.contains("unknown compute device"),
            "missing clear error for {invalid}: {err_text}"
        );

        let bad_rpc = server.request(json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "settings.set",
            "params": {"key": "enc.device", "value": invalid}
        }));
        assert!(
            bad_rpc["error"].is_object(),
            "RPC settings.set enc.device={invalid} unexpectedly succeeded: {bad_rpc}"
        );

        let unchanged = server.request(json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "settings.get",
            "params": {"key": "enc.device"}
        }));
        assert_eq!(unchanged["result"]["value"], json!(target));
    }
}

#[test]
fn mcp_tools_call_settings_set_and_get_sync_enc_device_stores_and_config() {
    let data = data_dir();
    let movies = data.join("movies");
    fs::create_dir_all(&movies).unwrap();
    fs::write(
        data.join("settings"),
        format!(
            "{}\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            movies.display()
        ),
    )
    .unwrap();
    let server = Server::start(&data);

    let read_settings_line_13 = || -> String {
        let text = fs::read_to_string(data.join("settings")).expect("read settings file");
        text.lines()
            .nth(12)
            .expect("settings line 13 present")
            .trim()
            .to_owned()
    };
    let read_studio_enc_device = || -> Option<String> {
        let text = fs::read_to_string(data.join("studio.json")).ok()?;
        let doc: Value = serde_json::from_str(&text).ok()?;
        doc.pointer("/overrides/enc.device")
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    let run_cli = |args: &[&str]| {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args(args)
            .output()
            .unwrap()
    };

    // 1. MCP tools/list advertises settings_get and settings_set.
    let listed = server.request(json!({
        "jsonrpc": "2.0",
        "id": 20,
        "method": "tools/list",
        "params": {}
    }));
    assert!(listed["error"].is_null(), "{listed}");
    let tool_names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(tool_names.contains(&"settings_get"), "{tool_names:?}");
    assert!(tool_names.contains(&"settings_set"), "{tool_names:?}");

    // 2. Initial enc.device is cpu across MCP settings_get, get_configuration, and settings line 13.
    let initial_get = server.call("settings_get", json!({"key": "enc.device"}));
    assert_eq!(initial_get["isError"], false, "{initial_get}");
    assert_eq!(initial_get["structuredContent"]["value"], "cpu");
    assert_eq!(read_settings_line_13(), "cpu");

    let probe = server.call("accelerator.probe", json!({}));
    assert_ne!(probe["isError"], true, "{probe}");
    let available_ids: Vec<String> = probe["structuredContent"]["devices"]
        .as_array()
        .expect("discovered devices array")
        .iter()
        .filter(|d| d["available"] == true)
        .filter_map(|d| d["id"].as_str().map(str::to_owned))
        .collect();
    assert!(available_ids.iter().any(|id| id == "cpu"));

    // 3. MCP tools/call settings_set updates studio.json, settings line 13, live config,
    //    MCP settings_get, dotted settings.get, get_configuration, and CLI --settings-get.
    let mut candidates = vec!["auto".to_owned()];
    candidates.extend(available_ids.iter().cloned());
    candidates.push("auto".to_owned());
    for id in &candidates {
        let set_resp = server.call("settings_set", json!({"key": "enc.device", "value": id}));
        assert_eq!(
            set_resp["isError"], false,
            "tools/call settings_set enc.device={id} failed: {set_resp}"
        );
        assert_eq!(set_resp["structuredContent"]["key"], "enc.device");
        assert_eq!(set_resp["structuredContent"]["value"], json!(id));

        assert_eq!(
            read_studio_enc_device().as_deref(),
            Some(id.as_str()),
            "studio.json enc.device did not sync for {id}"
        );
        assert_eq!(
            read_settings_line_13(),
            *id,
            "settings line 13 did not sync for {id}"
        );

        let mcp_get = server.call("settings_get", json!({"key": "enc.device"}));
        assert_eq!(mcp_get["isError"], false, "{mcp_get}");
        assert_eq!(mcp_get["structuredContent"]["value"], json!(id));

        let cfg = server.call("get_configuration", json!({}));
        assert_eq!(cfg["isError"], false, "{cfg}");
        assert_eq!(cfg["structuredContent"]["device"], json!(id));

        let dotted_get = server.request(json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "settings.get",
            "params": {"key": "enc.device"}
        }));
        assert!(dotted_get["error"].is_null(), "{dotted_get}");
        assert_eq!(dotted_get["result"]["value"], json!(id));

        let cli_get = run_cli(&["--settings-get", "enc.device"]);
        assert!(
            cli_get.status.success(),
            "{}",
            String::from_utf8_lossy(&cli_get.stderr)
        );
        let cli_json: Value = serde_json::from_slice(&cli_get.stdout).unwrap();
        assert_eq!(cli_json["value"], json!(id));
    }

    // 4. Reverse sync: set_configuration updates settings line 13 and self.cfg
    //    without rewriting studio.json, and MCP tools/call settings_get still
    //    syncs and returns the updated device immediately.
    let set_auto_first = server.call(
        "settings_set",
        json!({"key": "enc.device", "value": "auto"}),
    );
    assert_eq!(set_auto_first["isError"], false, "{set_auto_first}");
    assert_eq!(read_studio_enc_device().as_deref(), Some("auto"));
    let via_cfg = server.call("set_configuration", json!({"device": "cpu"}));
    assert_eq!(via_cfg["isError"], false, "{via_cfg}");
    assert_eq!(via_cfg["structuredContent"]["device"], "cpu");
    assert_eq!(read_settings_line_13(), "cpu");
    let mcp_after_cfg = server.call("settings_get", json!({"key": "enc.device"}));
    assert_eq!(mcp_after_cfg["isError"], false, "{mcp_after_cfg}");
    assert_eq!(mcp_after_cfg["structuredContent"]["value"], "cpu");

    let cli_set_auto = run_cli(&["--settings-set", "enc.device=auto"]);
    assert!(
        cli_set_auto.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_set_auto.stderr)
    );
    let mcp_after_cli = server.call("settings_get", json!({"key": "enc.device"}));
    assert_eq!(mcp_after_cli["isError"], false, "{mcp_after_cli}");
    assert_eq!(mcp_after_cli["structuredContent"]["value"], "auto");

    // 5. Strict validation: bad or unavailable values return isError: true and
    //    do not mutate studio.json, settings line 13, or live configuration.
    let set_auto = server.call(
        "settings_set",
        json!({"key": "enc.device", "value": "auto"}),
    );
    assert_eq!(set_auto["isError"], false, "{set_auto}");
    for invalid in [
        "",
        "bogus",
        "gpu",
        "npu",
        "npu:unavailable-device",
        "gpu:unavailable-device",
        "vulkan:unavailable-device",
        "directml:unavailable-device",
        "cuda:999",
    ] {
        let rejected = server.call(
            "settings_set",
            json!({"key": "enc.device", "value": invalid}),
        );
        assert_eq!(
            rejected["isError"], true,
            "tools/call settings_set enc.device={invalid:?} must fail with isError: true: {rejected}"
        );
        assert_eq!(read_studio_enc_device().as_deref(), Some("auto"));
        assert_eq!(read_settings_line_13(), "auto");
        let still_auto = server.call("settings_get", json!({"key": "enc.device"}));
        assert_eq!(still_auto["isError"], false, "{still_auto}");
        assert_eq!(still_auto["structuredContent"]["value"], "auto");
        let cfg_still_auto = server.call("get_configuration", json!({}));
        assert_eq!(cfg_still_auto["isError"], false, "{cfg_still_auto}");
        assert_eq!(cfg_still_auto["structuredContent"]["device"], "auto");
    }
}
