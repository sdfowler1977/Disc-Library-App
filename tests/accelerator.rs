//! End-to-end frame processing through the shipped CLI and local RPC server.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn data_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "disc-accelerator-{}-{}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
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
    // The product's filter computed independently: every output subpixel
    // blends the three source samples around its cell with bilinear taps
    // centred on the subpixel phase (p + 0.5) / scale - 0.5. The taps are
    // scaled by four so their pairwise products sum to sixteen at every
    // scale above one, and to the historical sixty-four at scale one.
    let taps = |phase: usize| -> [f64; 3] {
        if scale == 1 {
            return [1.0, 6.0, 1.0];
        }
        let offset = (phase as f64 + 0.5) / scale as f64 - 0.5;
        std::array::from_fn(|k| {
            let distance = k as f64 - 1.0 - offset;
            (1.0 - distance.abs()).max(0.0) * 4.0
        })
    };
    let wx = taps(x % scale);
    let wy = taps(y % scale);
    let denom = if scale == 1 { 64.0 } else { 16.0 };
    let mut sum = 0.0f64;
    for (dy, &ay) in wy.iter().enumerate() {
        for (dx, &ax) in wx.iter().enumerate() {
            let sx = (x / scale) as isize + dx as isize - 1;
            let sy = (y / scale) as isize + dy as isize - 1;
            let sx = sx.clamp(0, width as isize - 1) as usize;
            let sy = sy.clamp(0, height as isize - 1) as usize;
            sum += src[(sy * width + sx) * 3 + channel] as f64 * ax * ay;
        }
    }
    (sum / denom).round().clamp(0.0, 255.0) as u8
}

fn check_frame(path: &Path, src: &[u8], width: usize, height: usize, scale: usize) {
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
                let expected = reference(src, width, height, x, y, scale, channel);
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
    for scale in [1, 2, 3, 4] {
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

fn port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct Server {
    child: Child,
    port: u16,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(data: &Path) -> Self {
        if !data.join("settings").exists() {
            fs::write(
                data.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .unwrap();
        }
        let port = port();
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.starts_with("http://127.0.0.1:"), "{line:?}");
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .unwrap()
            .trim()
            .to_string();
        Self { child, port, key }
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
    let base_rows: Vec<_> = fs::read_to_string(data.join("settings")).unwrap().lines().take(16).map(str::to_owned).collect();
    assert_eq!(base_rows.len(), 15);
    let select = server.call(
        "accelerator.select",
        json!({"accelerator":"cpu","tile":32,"halo":2,"budget_ms":16.667}),
    );
    assert_ne!(select["isError"], true, "{select}");
    let after_rows: Vec<_> = fs::read_to_string(data.join("settings")).unwrap().lines().take(16).map(str::to_owned).collect();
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
    assert_eq!(bench["structuredContent"]["cpu_tile_count"], bench["structuredContent"]["tiles"]);
    assert_eq!(bench["structuredContent"]["width"], 520);
    assert_eq!(bench["structuredContent"]["height"], 518);
    check_frame(&out.join("frame.ppm"), &src, 260, 259, 2);
    let after = server.call("accelerator.probe", json!({}));
    assert_eq!(after["structuredContent"]["selected"], "cpu");
    assert_eq!(after["structuredContent"]["active_backend"], "cpu");
    assert_eq!(after["structuredContent"]["cpu_tile_count"], bench["structuredContent"]["tiles"]);
    drop(server);
    let restarted = Server::start(&data);
    let persisted = restarted.call("accelerator.probe", json!({}));
    assert_eq!(persisted["structuredContent"]["tile"], 32);
    assert_eq!(persisted["structuredContent"]["halo"], 2);
    assert_eq!(persisted["structuredContent"]["active_backend"], "none");
    let selection = restarted.call("accelerator.select", json!({"accelerator":"gpu","tile":48,"halo":3,"budget_ms":23.5}));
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
    assert!(catalog["result"]["tools"].as_array().unwrap().iter().any(|tool| tool["name"] == "denoise_grain.process"));
    let result = server.request(json!({"jsonrpc":"2.0","id":2,"method":"denoise_grain.process","params":{"width":1,"height":1,"rgba":"11223344","mode":"off"}}));
    assert!(result["error"].is_null(), "{result}");
    assert_eq!(result["result"]["rgba"], "11223344");
    let mut pixels: Vec<u8> = (0..64).map(|i| ((i * 37 + (i / 4) * 11) % 256) as u8).collect();
    let input_hex: String = pixels.iter().map(|byte| format!("{byte:02x}")).collect();
    disc_library::denoise_grain::process_rgba(4, 4, &mut pixels, disc_library::denoise_grain::Mode::Remove).unwrap();
    let expected_hex: String = pixels.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_ne!(expected_hex, input_hex, "remove mode did not change the noisy picture");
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
    assert!(probe["error"].is_null(), "{probe}");
    assert!(probe["result"]["requested"].is_string());
    let selected = server.request(json!({"jsonrpc":"2.0","id":3,"method":"accelerator.select","params":{"accelerator":"cpu","tile":32,"halo":2,"budget_ms":16.667}}));
    assert_eq!(selected["result"]["selected"], "cpu", "{selected}");
    let first_dir = data.join("first");
    let first = server.request(json!({"jsonrpc":"2.0","id":4,"method":"accelerator.bench","params":{"input":input,"out":first_dir,"scale":2}}));
    assert!(first["error"].is_null(), "{first}");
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
    assert!(second["error"].is_null(), "{second}");
    assert_eq!(
        fs::read(second_dir.join("frame.ppm")).unwrap(),
        original,
        "tile choice changed deterministic output"
    );
    assert!(second["result"]["tiles"].as_u64().unwrap() < plane_tiles);
}

// On Windows the compute path is compiled for every architecture and a
// DirectX device may answer, so "no accelerator answers" is no longer a
// property of the platform; the identical-CPU-output property is proved on
// the platforms where the probe always falls back.
#[cfg(not(windows))]
#[test]
fn unavailable_accelerators_use_identical_cpu_output() {
    let data = data_dir();
    let input = data.join("narrow.ppm");
    let source = color_frame(&input, 1, 4096);
    let mut expected = Vec::new();
    for mode in ["cpu", "npu", "gpu", "dsp", "auto"] {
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
        for scale in [1, 2, 3, 4] {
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
            check_frame(&out.join("frame.ppm"), &source, 35, 29, scale);
        }
    }
}

#[test]
fn serve_device_vocabulary_is_accepted_and_persisted() {
    let data = data_dir();
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).unwrap();
    // The 16-row base layout with a real movie folder and MCP enabled: a
    // settings change through the running server validates the whole
    // configuration, and the headless server only starts with MCP on.
    fs::write(
        data.join("settings"),
        format!(
            "{}\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\nnormal\noff\n",
            movies.display()
        ),
    )
    .unwrap();
    let server = Server::start(&data);
    for device in ["auto", "cpu", "npu", "gpu", "dsp", "cuda:0", "vulkan:1", "gpu:2"] {
        let set = server.call("set_configuration", json!({"device": device}));
        assert_ne!(set["isError"], true, "{device}: {set}");
        assert_eq!(set["structuredContent"]["device"], device);
        let config = server.call("get_configuration", json!({}));
        assert_eq!(config["structuredContent"]["device"], device);
    }
    let refused = server.call("set_configuration", json!({"device": "metal"}));
    assert_eq!(refused["isError"], true, "{refused}");
    drop(server);
    // The last accepted device survives a restart of the server process.
    let rows: Vec<String> = fs::read_to_string(data.join("settings"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(rows[12], "gpu:2");
    let restarted = Server::start(&data);
    let config = restarted.call("get_configuration", json!({}));
    assert_eq!(config["structuredContent"]["device"], "gpu:2");
}
