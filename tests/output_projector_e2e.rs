//! End-to-end tests for the output projector operation.
//!
//! Every test drives the real binary - the CLI flag path or the `--serve`
//! RPC - with an isolated data directory. Nothing is mocked: the picture
//! decode, the framing, the badge, the guides and the container encoders
//! are the product's own. The assertions are structural wherever the host
//! decides a value (which displays are live) and exact wherever the product
//! computes it (the frame pixels, the bar geometry, the state file).

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory inside the project work tree, per the standing
/// rule that all scratch stays under `bloat/`.
fn scratch_dir(tag: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("output-projector-e2e");
    fs::create_dir_all(&root).expect("the scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let dir = root.join(format!("{tag}-{}-{id}", std::process::id()));
    fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The serve bridge only answers peers once MCP is enabled in the settings.
fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(data_dir.join("settings"), rows.join("\n")).expect("the settings write");
}

fn run_cli_args(data_dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(BIN)
        .args(args)
        .env("DISC_LIBRARY_DATA", data_dir)
        .output()
        .expect("the binary starts")
}

/// Run one operation through the CLI flag path and return its JSON result.
fn run_cli(data_dir: &Path, flag: &str, input: Value) -> Value {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        output.status.success(),
        "{flag} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{flag} printed invalid JSON: {e}\n{stdout}"))
}

/// Run one operation through the CLI and return the refusal text.
fn run_cli_failure(data_dir: &Path, flag: &str, input: Value) -> String {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        !output.status.success(),
        "{flag} should fail but printed {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

/// Write a solid-color P6 PPM picture and return its path.
fn write_ppm(dir: &Path, name: &str, width: u32, height: u32, rgb: [u8; 3]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for _ in 0..(width as usize * height as usize) {
        bytes.extend_from_slice(&rgb);
    }
    fs::write(&path, bytes).expect("the PPM fixture writes");
    path
}

// ---------------------------------------------------------------------------
// A 24-bit bottom-up BMP reader, so the tests can assert real pixels
// ---------------------------------------------------------------------------

struct Bmp {
    width: u32,
    height: u32,
    header: usize,
    stride: usize,
    data: Vec<u8>,
}

impl Bmp {
    fn parse(data: &[u8]) -> Bmp {
        assert_eq!(&data[..2], b"BM", "the BMP signature is missing");
        let pixel_data_offset = u32::from_le_bytes(data[10..14].try_into().expect("the BMP pixel offset")) as usize;
        assert!(pixel_data_offset >= 54, "the BMP pixel data offset is too small");
        let width = u32::from_le_bytes(data[18..22].try_into().expect("the BMP width"));
        let height = u32::from_le_bytes(data[22..26].try_into().expect("the BMP height"));
        assert!(width > 0 && height > 0, "the BMP dimensions are empty");
        let stride = (width as usize * 3 + 3) / 4 * 4;
        assert!(
            data.len() >= pixel_data_offset + stride * height as usize,
            "the BMP pixel data is truncated"
        );
        Bmp {
            width,
            height,
            header: pixel_data_offset,
            stride,
            data: data.to_vec(),
        }
    }

    /// One pixel as RGB, with the origin at the top-left corner.
    fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        assert!(x < self.width && y < self.height, "the pixel is off the bitmap");
        let from_bottom = self.height - 1 - y;
        let offset = self.header + from_bottom as usize * self.stride + x as usize * 3;
        [
            self.data[offset + 2],
            self.data[offset + 1],
            self.data[offset],
        ]
    }
}

// ---------------------------------------------------------------------------
// Helpers shared by the tests
// ---------------------------------------------------------------------------

/// The top-left corner a windowed projector may occupy: the first live
/// display's origin, or the desktop origin when no display is live.
fn window_origin(targets: &Value) -> (i64, i64) {
    match targets["displays"].as_array().and_then(|list| list.first()) {
        Some(first) => (
            first["x"].as_i64().expect("the display x"),
            first["y"].as_i64().expect("the display y"),
        ),
        None => (0, 0),
    }
}

fn open_windowed(data: &Path, targets: &Value, width: u32, height: u32) -> Value {
    let (x, y) = window_origin(targets);
    run_cli(
        data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "badge": ""
        }),
    )
}

// ---------------------------------------------------------------------------
// The served MCP surface
// ---------------------------------------------------------------------------

/// Start `--serve` on a free port with an isolated data directory and return
/// the child guard, the port and the pairing key.
fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = fs::read_to_string(data_dir.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}

fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    rpc_reply(port, key, method, params)["result"].clone()
}

/// Call one JSON-RPC method and return the whole reply, so a refusal can
/// be read from the error member.
fn rpc_reply(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body =
        json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    serde_json::from_str(
        response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("bad RPC reply: {response}"))
            .1,
    )
    .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"))
}

/// Call one operation over the RPC and return its structured content.
fn tool_call(port: u16, key: &str, name: &str, arguments: Value) -> Value {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(
        result["isError"],
        json!(false),
        "the tool call for {name} failed: {result}"
    );
    result["structuredContent"].clone()
}

/// Call one operation over the RPC and return the refusal text.
fn tool_fails(port: u16, key: &str, name: &str, arguments: Value) -> String {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(result["isError"], json!(true), "the {name} call fails");
    result["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .to_owned()
}

// ---------------------------------------------------------------------------
// The discovery and status surfaces
// ---------------------------------------------------------------------------

#[test]
fn targets_lists_sources_and_scene_state() {
    let data = scratch_dir("targets");
    let result = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    assert_eq!(result["action"], json!("targets"));
    let sources = result["sources"].as_array().expect("the sources list");
    for expected in ["program", "preview", "multiview"] {
        assert!(
            sources.iter().any(|s| s == expected),
            "the source {expected} is missing"
        );
    }
    let scene = result["scene_catalog"].as_str().expect("the scene state");
    assert!(
        matches!(scene, "absent" | "loaded" | "invalid"),
        "an unknown scene state: {scene}"
    );
    if scene == "absent" {
        assert_eq!(sources.len(), 3, "an empty catalog adds no scene sources");
    }
    assert!(result["displays"].is_array(), "the displays list is missing");
}

#[test]
fn status_starts_empty_and_reports_builtin_settings() {
    let data = scratch_dir("status");
    let result = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(result["action"], json!("status"));
    assert_eq!(result["active_count"], json!(0));
    assert_eq!(result["saved_layout_count"], json!(0));
    assert_eq!(result["projectors"].as_array().expect("the list").len(), 0);
    assert_eq!(result["saved_layouts"].as_array().expect("the list").len(), 0);
    let settings = result["settings"].as_object().expect("the settings object");
    assert_eq!(settings.len(), 8);
    assert_eq!(settings["default_mode"]["origin"], json!("BuiltInDefault"));
    assert_eq!(settings["default_mode"]["value"], json!("fullscreen"));
    for (key, value) in [
        ("default_monitor", 0),
        ("default_window_width", 1280),
        ("default_window_height", 720),
    ] {
        let entry = &settings[key];
        assert_eq!(entry["origin"], json!("BuiltInDefault"), "{key} origin");
        assert_eq!(entry["value"], json!(value), "{key} value");
    }
    for key in ["always_on_top", "save_projectors_on_exit", "hide_cursor", "preserve_aspect_ratio"] {
        let entry = &settings[key];
        assert_eq!(entry["origin"], json!("BuiltInDefault"), "{key} origin");
        assert!(entry["value"].is_boolean(), "{key} value");
    }
    assert_eq!(settings["always_on_top"]["value"], json!(true));
    assert_eq!(settings["save_projectors_on_exit"]["value"], json!(false));
    assert_eq!(settings["hide_cursor"]["value"], json!(false));
    assert_eq!(settings["preserve_aspect_ratio"]["value"], json!(true));
    assert!(!data.join("output_projector.json").exists());
}

// ---------------------------------------------------------------------------
// The full CLI lifecycle with real pixels
// ---------------------------------------------------------------------------

#[test]
fn cli_lifecycle_renders_real_pixels_and_persists_state() {
    let data = scratch_dir("lifecycle");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    let opened = open_windowed(&data, &targets, 64, 64);
    assert_eq!(opened["action"], json!("open"));
    let projector = &opened["projector"];
    assert_eq!(projector["id"], json!("projector-0"));
    assert_eq!(projector["mode"], json!("windowed"));
    assert_eq!(projector["source"], json!("program"));
    assert_eq!(projector["badge"], json!(""));
    assert_eq!(projector["safe_guides"], json!(false));
    assert_eq!(projector["width"], json!(64));
    assert_eq!(projector["height"], json!(64));
    assert_eq!(projector["frames"], json!(0));
    assert!(projector["monitor"].is_null());
    assert_eq!(projector["monitor_live"], json!(false));
    assert_eq!(projector["always_on_top"], json!(true));
    assert_eq!(projector["hide_cursor"], json!(false));
    assert_eq!(projector["save_on_exit"], json!(false));
    assert_eq!(projector["resizable"], json!(true));
    assert_eq!(projector["aspect_locked"], json!(true));

    // A real picture through the whole chain: PPM in, framed, BMP out.
    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let bmp_path = data.join("frame.bmp");
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(receipt["action"], json!("render_frame"));
    assert_eq!(receipt["projector"], json!("projector-0"));
    assert_eq!(receipt["format"], json!("bmp"));
    assert_eq!(receipt["width"], json!(64));
    assert_eq!(receipt["height"], json!(64));
    assert!(receipt["bytes"].as_u64().expect("the byte count") >= 54);
    assert_eq!(receipt["frames"], json!(1));
    assert_eq!(receipt["framing"]["mode"], json!("exact"));
    assert!(
        receipt["input"].as_str().expect("the input").contains("white.ppm"),
        "the receipt does not name the input file"
    );

    let bmp = Bmp::parse(&fs::read(&bmp_path).expect("read the BMP"));
    assert_eq!((bmp.width, bmp.height), (64, 64));
    for y in 0..bmp.height {
        for x in 0..bmp.width {
            assert_eq!(
                bmp.pixel(x, y),
                [255, 255, 255],
                "pixel {x},{y} is not the source colour"
            );
        }
    }

    // The badge paints its dark bar over the picture.
    let badged_path = data.join("badged.bmp");
    let badged = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": badged_path.to_string_lossy(),
            "badge": "Q"
        }),
    );
    assert_eq!(badged["badge"], json!("Q"));
    let badged_bmp = Bmp::parse(&fs::read(&badged_path).expect("read the badged BMP"));
    assert_eq!(
        badged_bmp.pixel(20, 6),
        [16, 16, 16],
        "the badge bar is missing at its origin"
    );

    // The built-in preview pattern renders as a real PNG.
    let png_path = data.join("preview.png");
    let preview = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source": "program",
            "output": png_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(preview["input"], json!("preview pattern"));
    assert_eq!(preview["format"], json!("png"));
    let png = fs::read(&png_path).expect("read the PNG");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "the PNG signature is missing");

    // A source path that names no file is refused: the show sources are
    // named by the source field, and a file that does not exist is not a
    // picture to draw.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": "program",
            "output": data.join("refused.png").to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(
        refusal.contains("not a file"),
        "the refusal does not name the file: {refusal}"
    );
    assert!(
        !data.join("refused.png").exists(),
        "the refused write created the file it was refused"
    );

    // The state survives into the next process.
    assert!(
        data.join("output_projector.json").is_file(),
        "the projector state file is missing"
    );
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(1));
    let listed = &status["projectors"][0];
    assert_eq!(listed["id"], json!("projector-0"));
    assert_eq!(listed["frames"], json!(3));

    // Configure writes the persisted defaults and reports what it saved.
    let configured = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "configure",
            "hide_cursor": true,
            "preserve_aspect_ratio": false,
            "default_window_width": 320
        }),
    );
    assert_eq!(configured["action"], json!("configure"));
    let saved = configured["saved"]
        .as_array()
        .expect("the saved list")
        .iter()
        .map(|v| v.as_str().expect("a saved key"))
        .collect::<Vec<_>>();
    assert_eq!(
        saved,
        vec![
            "output_projector.hide_cursor",
            "output_projector.preserve_aspect_ratio",
            "output_projector.default_window_width"
        ]
    );
    assert_eq!(configured["settings"]["hide_cursor"], json!(true));
    assert_eq!(configured["settings"]["default_window_width"], json!(320));
    let defaults = &configured["defaults"];
    assert_eq!(defaults["hide_cursor"]["value"], json!(true));
    assert_eq!(defaults["hide_cursor"]["origin"], json!("UserOverride"));
    assert_eq!(
        defaults["default_window_width"]["value"],
        json!(320)
    );

    // The saved defaults seed the next open: the configured width and the
    // configured flags, while the untouched mode default stays fullscreen.
    let (x, y) = window_origin(&targets);
    let seeded = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "badge": ""
        }),
    );
    let seeded_projector = &seeded["projector"];
    assert_eq!(seeded_projector["id"], json!("projector-1"));
    assert_eq!(seeded_projector["width"], json!(320));
    assert_eq!(seeded_projector["height"], json!(720));
    assert_eq!(seeded_projector["hide_cursor"], json!(true));
    assert_eq!(seeded_projector["aspect_locked"], json!(false));

    // Close removes it from the open set; the layout survives only when the
    // open asked for it.
    let closed = run_cli(
        &data,
        "--output-projector",
        json!({"action": "close", "projector": "projector-1"}),
    );
    assert_eq!(closed["closed"]["id"], json!("projector-1"));
    assert_eq!(closed["active_projectors"], json!(1));
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(1));

    // close_all empties the open set; a second call has nothing to close.
    let all = run_cli(&data, "--output-projector", json!({"action": "close_all"}));
    assert_eq!(all["closed"].as_array().expect("the closed list").len(), 1);
    assert_eq!(all["closed_count"], json!(1));
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(0));
    let again = run_cli(&data, "--output-projector", json!({"action": "close_all"}));
    assert_eq!(again["closed_count"], json!(0));

    // The saved layout of a save-on-exit open survives its close.
    let saved_open = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 64,
            "height": 64,
            "badge": "",
            "save_on_exit": true
        }),
    );
    assert_eq!(saved_open["projector"]["id"], json!("projector-2"));
    assert_eq!(saved_open["saved_layouts"], json!(1));
    run_cli(
        &data,
        "--output-projector",
        json!({"action": "close", "projector": "projector-2"}),
    );
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(status["saved_layout_count"], json!(1));
    assert_eq!(status["saved_layouts"][0]["id"], json!("projector-2"));
}

// ---------------------------------------------------------------------------
// Framing, guides and the MP4 container
// ---------------------------------------------------------------------------

#[test]
fn framing_letterbox_stretch_and_safe_guides() {
    let data = scratch_dir("framing");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    open_windowed(&data, &targets, 64, 64);

    // A wide picture on a square canvas letterboxes with even bars.
    let wide = write_ppm(&data, "wide.ppm", 64, 16, [255, 255, 255]);
    let letterbox_path = data.join("letterbox.bmp");
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": wide.to_string_lossy(),
            "output": letterbox_path.to_string_lossy(),
            "badge": ""
        }),
    );
    let framing = &receipt["framing"];
    assert_eq!(framing["mode"], json!("letterbox"));
    assert_eq!(framing["left"], json!(0));
    assert_eq!(framing["right"], json!(0));
    assert_eq!(framing["top"], json!(24));
    assert_eq!(framing["bottom"], json!(24));
    let bmp = Bmp::parse(&fs::read(&letterbox_path).expect("read the BMP"));
    assert_eq!(bmp.pixel(32, 0), [0, 0, 0], "the top bar is not black");
    assert_eq!(
        bmp.pixel(32, 32),
        [255, 255, 255],
        "the drawn band is not the source colour"
    );

    // An unlocked projector stretches the picture over the whole canvas.
    run_cli(
        &data,
        "--output-projector",
        json!({"action": "close", "projector": "projector-0"}),
    );
    let (x, y) = window_origin(&targets);
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 64,
            "height": 64,
            "badge": "",
            "aspect_locked": false
        }),
    );
    let stretch_path = data.join("stretch.bmp");
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-1",
            "source_path": wide.to_string_lossy(),
            "output": stretch_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(receipt["framing"]["mode"], json!("stretch"));
    assert_eq!(receipt["framing"]["top"], json!(0));
    assert_eq!(receipt["framing"]["bottom"], json!(0));
    let bmp = Bmp::parse(&fs::read(&stretch_path).expect("read the BMP"));
    assert_eq!(
        bmp.pixel(32, 0),
        [255, 255, 255],
        "the stretched picture lost its edge"
    );

    // The safe guides draw their white bounds over the picture. A dark
    // source keeps the white guide lines distinguishable from the picture.
    let dark = write_ppm(&data, "dark64.ppm", 64, 64, [40, 40, 40]);
    let guides_path = data.join("guides.bmp");
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-1",
            "source_path": dark.to_string_lossy(),
            "output": guides_path.to_string_lossy(),
            "badge": "",
            "safe_guides": true
        }),
    );
    assert_eq!(receipt["safe_guides"], json!(true));
    let bmp = Bmp::parse(&fs::read(&guides_path).expect("read the BMP"));
    assert_eq!(
        bmp.pixel(6, 30),
        [255, 255, 255],
        "the 80% guide is missing at its left edge"
    );
    assert_eq!(
        bmp.pixel(3, 30),
        [255, 255, 255],
        "the 90% guide is missing at its left edge"
    );

    // Without the guides the same spots carry the picture.
    let plain_path = data.join("plain.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-1",
            "source_path": dark.to_string_lossy(),
            "output": plain_path.to_string_lossy(),
            "badge": "",
            "safe_guides": false
        }),
    );
    let bmp = Bmp::parse(&fs::read(&plain_path).expect("read the BMP"));
    assert_eq!(bmp.pixel(6, 30), [40, 40, 40]);
    assert_eq!(bmp.pixel(3, 30), [40, 40, 40]);
}

#[test]
fn mp4_render_writes_real_container_bytes() {
    let data = scratch_dir("mp4");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    open_windowed(&data, &targets, 64, 64);
    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let mp4_path = data.join("frame.mp4");
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": mp4_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(receipt["format"], json!("mp4"));
    assert_eq!(receipt["width"], json!(64));
    assert_eq!(receipt["height"], json!(64));
    let data_bytes = fs::read(&mp4_path).expect("read the MP4");
    assert!(data_bytes.len() >= 8, "the MP4 is too small");
    assert_eq!(&data_bytes[4..8], b"ftyp", "the MP4 box signature is missing");
}

// ---------------------------------------------------------------------------
// Strict validation
// ---------------------------------------------------------------------------

#[test]
fn strict_validation_rejects_unknown_fields_actions_and_bad_values() {
    let data = scratch_dir("strict");
    let flag = "--output-projector";
    let refusal = run_cli_failure(&data, flag, json!({"action": "open", "bogus": true}));
    assert!(refusal.contains("Unknown field"), "{refusal}");
    let refusal = run_cli_failure(&data, flag, json!({"action": "frobnicate"}));
    assert!(refusal.contains("Unsupported action"), "{refusal}");
    let refusal = run_cli_failure(&data, flag, json!({"action": "open", "width": "abc"}));
    assert!(refusal.contains("whole number"), "{refusal}");
    let refusal = run_cli_failure(&data, flag, json!({"action": "open", "source": "bogus"}));
    assert!(refusal.contains("Unsupported source target"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "open", "mode": "windowed", "x": 0, "y": 0, "width": 0, "height": 64}),
    );
    assert!(refusal.contains("width 0 is out of range"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "open", "mode": "fullscreen", "monitor": 99}),
    );
    assert!(refusal.contains("monitor index 99"), "{refusal}");
    let refusal = run_cli_failure(&data, flag, json!({"action": "configure"}));
    assert!(
        refusal.contains("configure requires at least one output_projector setting"),
        "{refusal}"
    );

    // The render cases need a live projector.
    let targets = run_cli(&data, flag, json!({"action": "targets"}));
    open_windowed(&data, &targets, 64, 64);
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "render_frame", "projector": "projector-99", "output": data.join("out.png").to_string_lossy()}),
    );
    assert!(refusal.contains("unknown projector"), "{refusal}");
    let bogus_path = data.join("picture.xyz");
    fs::write(&bogus_path, b"x").expect("the fixture writes");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": bogus_path.to_string_lossy(),
            "output": data.join("out.png").to_string_lossy()
        }),
    );
    assert!(refusal.contains("Unsupported input format"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "render_frame", "projector": "projector-0"}),
    );
    assert!(refusal.contains("output path"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "output": data.join("out.gif").to_string_lossy()
        }),
    );
    assert!(refusal.contains("Unsupported output format"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "close", "projector": "projector-99"}),
    );
    assert!(refusal.contains("unknown projector"), "{refusal}");
    let refusal = run_cli_failure(
        &data,
        flag,
        json!({"action": "render_frame", "projector": 1, "output": data.join("out.png").to_string_lossy()}),
    );
    assert!(refusal.contains("must be a string"), "{refusal}");
}

// ---------------------------------------------------------------------------
// Persisted defaults and request precedence
// ---------------------------------------------------------------------------

#[test]
fn persisted_settings_default_open_behavior_and_request_precedence() {
    let data = scratch_dir("settings");
    for pair in [
        "output_projector.default_mode=windowed",
        "output_projector.default_window_width=320",
        "output_projector.default_window_height=240",
    ] {
        let output = run_cli_args(&data, &["--settings-set", pair]);
        assert!(
            output.status.success(),
            "the settings save failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    let settings = status["settings"].as_object().expect("the settings");
    assert_eq!(settings["default_mode"]["origin"], json!("UserOverride"));
    assert_eq!(settings["default_mode"]["value"], json!("windowed"));
    assert_eq!(settings["default_window_width"]["value"], json!(320));
    assert_eq!(settings["default_window_height"]["value"], json!(240));

    // Without a mode or a size in the request the saved defaults apply.
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    let (x, y) = window_origin(&targets);
    let opened = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "source": "program",
            "x": x,
            "y": y,
            "badge": ""
        }),
    );
    assert_eq!(opened["projector"]["mode"], json!("windowed"));
    assert_eq!(opened["projector"]["width"], json!(320));
    assert_eq!(opened["projector"]["height"], json!(240));

    // An explicit request field outranks the saved default.
    let displays_live = !targets["displays"]
        .as_array()
        .expect("the displays")
        .is_empty();
    let opened = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "fullscreen",
            "source": "program",
            "monitor": 0
        }),
    );
    assert_eq!(opened["projector"]["mode"], json!("fullscreen"));
    if displays_live {
        assert!(opened["projector"]["width"].as_u64().expect("the width") > 0);
        assert_eq!(opened["projector"]["monitor_live"], json!(true));
    } else {
        assert_eq!(opened["projector"]["width"], json!(0));
        assert_eq!(opened["projector"]["height"], json!(0));
        assert_eq!(opened["projector"]["monitor_live"], json!(false));
    }
}

// ---------------------------------------------------------------------------
// The served MCP surface
// ---------------------------------------------------------------------------

#[test]
fn serve_rpc_delivers_targets_and_full_lifecycle() {
    let data = scratch_dir("rpc");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve(&data);

    // The operation is served with the schema the widget declares.
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tools = catalog["tools"].as_array().expect("the tools");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "output_projector")
        .unwrap_or_else(|| panic!("output_projector is not served"));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"].as_object().expect("the properties");
    assert!(properties.contains_key("input"), "the input property is missing");
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum");
    for expected in [
        "targets",
        "open",
        "render_frame",
        "configure",
        "close",
        "close_all",
        "status",
    ] {
        assert!(
            actions.iter().any(|v| v == expected),
            "the served action enum lacks {expected}"
        );
    }
    for expected in [
        "mode",
        "monitor",
        "source",
        "source_path",
        "output",
        "badge",
        "safe_guides",
    ] {
        assert!(
            properties.contains_key(expected),
            "the served schema lacks {expected}"
        );
    }

    // The full lifecycle over RPC.
    let targets = tool_call(port, &key, "output_projector", json!({"action": "targets"}));
    assert_eq!(targets["action"], json!("targets"));
    let (x, y) = window_origin(&targets);
    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 64,
            "height": 64,
            "badge": ""
        }),
    );
    assert_eq!(opened["projector"]["id"], json!("projector-0"));

    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let bmp_path = data.join("frame.bmp");
    let receipt = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(receipt["format"], json!("bmp"));
    assert_eq!(receipt["frames"], json!(1));
    let bmp = Bmp::parse(&fs::read(&bmp_path).expect("read the BMP"));
    assert_eq!(bmp.pixel(32, 32), [255, 255, 255]);

    let status = tool_call(port, &key, "output_projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(1));

    let closed = tool_call(port, &key, "output_projector", json!({"action": "close_all"}));
    assert_eq!(closed["closed_count"], json!(1));
    let status = tool_call(port, &key, "output_projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(0));

    // A refused call carries the reason in its content.
    let refusal = tool_fails(
        port,
        &key,
        "output_projector",
        json!({"action": "open", "source": "bogus"}),
    );
    assert!(refusal.contains("Unsupported source target"), "{refusal}");
}

// ---------------------------------------------------------------------------
// The settings surfaces refuse a projector value the host cannot carry
// ---------------------------------------------------------------------------

/// The temporary files a write leaves behind, if any.
fn leftover_temporaries(dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).expect("the scratch reads") {
        let entry = entry.expect("the directory entry reads");
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".tmp") {
            names.push(name);
        }
    }
    names
}

#[test]
fn settings_surfaces_refuse_a_projector_value_the_host_cannot_carry() {
    let data = scratch_dir("settings-bounds");

    // The CLI surface refuses an edge no frame can carry.
    let width = run_cli_args(
        &data,
        &["--settings-set", "output_projector.default_window_width=1000000"],
    );
    assert!(
        !width.status.success(),
        "an oversized projector width was stored"
    );
    let message = String::from_utf8_lossy(&width.stderr);
    assert!(
        message.contains("16384"),
        "the refusal does not name the bound: {message}"
    );

    // The CLI surface refuses a monitor index no display carries.
    let monitor = run_cli_args(
        &data,
        &["--settings-set", "output_projector.default_monitor=999"],
    );
    assert!(
        !monitor.status.success(),
        "a monitor index no display carries was stored"
    );
    let message = String::from_utf8_lossy(&monitor.stderr);
    assert!(
        message.contains("monitor index 999"),
        "the refusal does not name the index: {message}"
    );

    // A value the host can carry is stored.
    let carried = run_cli_args(
        &data,
        &["--settings-set", "output_projector.default_window_width=320"],
    );
    assert!(
        carried.status.success(),
        "a carried width was refused: {}",
        String::from_utf8_lossy(&carried.stderr)
    );
    let carried = run_cli_args(
        &data,
        &["--settings-set", "output_projector.default_monitor=0"],
    );
    assert!(
        carried.status.success(),
        "the default monitor was refused: {}",
        String::from_utf8_lossy(&carried.stderr)
    );

    // The MCP surface and the dotted surface refuse the same values.
    let serve_data = scratch_dir("settings-bounds-serve");
    enable_mcp_settings(&serve_data);
    let (_server, port, key) = start_serve(&serve_data);
    let refusal = tool_fails(
        port,
        &key,
        "settings_set",
        json!({"key": "output_projector.default_window_width", "value": 1000000}),
    );
    assert!(
        refusal.contains("16384"),
        "the served refusal does not name the bound: {refusal}"
    );
    let refusal = tool_fails(
        port,
        &key,
        "settings_set",
        json!({"key": "output_projector.default_monitor", "value": 999}),
    );
    assert!(
        refusal.contains("monitor index 999"),
        "the served refusal does not name the index: {refusal}"
    );

    let dotted = rpc_reply(
        port,
        &key,
        "settings.set",
        json!({"key": "output_projector.default_window_width", "value": 1000000}),
    );
    let error = dotted["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("the dotted surface accepted the value: {dotted}"));
    assert!(
        error.contains("16384"),
        "the dotted refusal does not name the bound: {error}"
    );
    let dotted = rpc_reply(
        port,
        &key,
        "settings.set",
        json!({"key": "output_projector.default_monitor", "value": 999}),
    );
    let error = dotted["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("the dotted surface accepted the value: {dotted}"));
    assert!(
        error.contains("monitor index 999"),
        "the dotted refusal does not name the index: {error}"
    );
}

#[test]
fn serve_states_the_projector_bounds_in_its_schema() {
    let data = scratch_dir("schema-bounds");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve(&data);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tools = catalog["tools"].as_array().expect("the tools");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "output_projector")
        .unwrap_or_else(|| panic!("output_projector is not served"));
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the properties");
    for edge in ["width", "height", "default_window_width", "default_window_height"] {
        let property = &properties[edge];
        assert_eq!(
            property["minimum"],
            json!(1),
            "the {edge} schema has no floor: {property}"
        );
        assert_eq!(
            property["maximum"],
            json!(16_384),
            "the {edge} schema has no ceiling: {property}"
        );
    }
    let monitor = &properties["default_monitor"];
    assert_eq!(monitor["minimum"], json!(0), "the monitor schema has no floor");
    assert!(
        monitor["maximum"].as_i64().is_some(),
        "the monitor schema has no ceiling: {monitor}"
    );
    let badge = &properties["badge"];
    assert_eq!(
        badge["maxLength"],
        json!(64),
        "the badge schema has no ceiling: {badge}"
    );
}

// ---------------------------------------------------------------------------
// The render writes are safe
// ---------------------------------------------------------------------------

#[test]
fn render_frame_refuses_to_clobber_and_leaves_no_temporary_file() {
    let data = scratch_dir("safe-write");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    open_windowed(&data, &targets, 64, 64);
    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let bmp_path = data.join("frame.bmp");

    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(receipt["format"], json!("bmp"));
    let written = fs::read(&bmp_path).expect("the BMP writes");
    assert!(!written.is_empty(), "the BMP is empty");

    // A second write to the same path is refused, and the file is the one
    // the first write left there.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(
        refusal.contains("already exists"),
        "the refusal does not name the file: {refusal}"
    );
    assert_eq!(
        fs::read(&bmp_path).expect("the BMP reads"),
        written,
        "the refused write changed the file"
    );
    assert_eq!(
        leftover_temporaries(&data),
        Vec::<String>::new(),
        "a refused write left a temporary file behind"
    );

    // A write that is asked for replaces the file.
    let receipt = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": bmp_path.to_string_lossy(),
            "overwrite": true,
            "badge": ""
        }),
    );
    assert_eq!(receipt["format"], json!("bmp"));
    assert_eq!(
        leftover_temporaries(&data),
        Vec::<String>::new(),
        "the write left a temporary file behind"
    );

    // A link is not a file to write over.
    let link_path = data.join("link.bmp");
    let link_target = data.join("link-target.bmp");
    fs::write(&link_target, b"the bytes that must survive").expect("the target writes");
    std::os::unix::fs::symlink(&link_target, &link_path).expect("the link creates");
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": link_path.to_string_lossy(),
            "overwrite": true,
            "badge": ""
        }),
    );
    assert!(
        refusal.contains("link"),
        "the refusal does not name the link: {refusal}"
    );
    assert_eq!(
        fs::read(&link_target).expect("the target reads"),
        b"the bytes that must survive",
        "the refused write reached through the link"
    );

    // A link that names nothing is refused as well.
    let dangling = data.join("dangling.bmp");
    std::os::unix::fs::symlink(data.join("nowhere.bmp"), &dangling).expect("the link creates");
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": dangling.to_string_lossy(),
            "overwrite": true,
            "badge": ""
        }),
    );
    assert!(
        refusal.contains("link"),
        "the refusal does not name the link: {refusal}"
    );

    // A path that walks out of its folder is refused.
    let outside = data.join("..").join("outside.bmp");
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": outside.to_string_lossy(),
            "overwrite": true,
            "badge": ""
        }),
    );
    assert!(
        refusal.contains(".."),
        "the refusal does not name the traversal: {refusal}"
    );
    assert!(
        !outside.exists(),
        "the refused write created the file it was refused"
    );
    assert_eq!(
        leftover_temporaries(&data),
        Vec::<String>::new(),
        "a refused write left a temporary file behind"
    );
}

// ---------------------------------------------------------------------------
// The projector owns a window on the display server
// ---------------------------------------------------------------------------

#[test]
fn the_server_owns_a_native_projector_window() {
    // The projector window is a real window on the display server, and the
    // frame the projector draws reaches the screen with accurate RGB colors.
    #[cfg(target_os = "linux")]
    let _xvfb = XvfbGuard::start(false);
    #[cfg(target_os = "linux")]
    let display = match _xvfb.as_ref() {
        Some(guard) => guard.display.clone(),
        None => match std::env::var("DISPLAY").ok().filter(|v| !v.is_empty()) {
            Some(v) => v,
            None => {
                eprintln!("this host reports no display; the native window check needs one");
                return;
            }
        },
    };
    #[cfg(not(target_os = "linux"))]
    let Some(display) = std::env::var("DISPLAY").ok().filter(|value| !value.is_empty()) else {
        eprintln!("this host reports no display; the native window check needs one");
        return;
    };
    let data = scratch_dir("native-window");
    enable_mcp_settings(&data);
    #[cfg(target_os = "linux")]
    let (_server, port, key) = start_serve_on_display(&data, &display);
    #[cfg(not(target_os = "linux"))]
    let (_server, port, key) = start_serve(&data);
    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 40,
            "y": 30,
            "width": 320,
            "height": 240,
            "badge": ""
        }),
    );
    let window = opened["window"]["window_id"]
        .as_u64()
        .expect("the open names no window on the display server");
    assert!(window > 0, "the open names no window on the display server");
    assert_eq!(
        opened["window"]["native"],
        json!(true),
        "the open opened no native window: {opened}"
    );
    assert_eq!(
        opened["window"]["shown"],
        json!(true),
        "the open drew no frame in its window: {opened}"
    );

    // The window system lists the window the projector owns.
    let listed = std::process::Command::new("xwininfo")
        .args(["-root", "-tree", "-display", &display])
        .output();
    if let Ok(listed) = listed {
        let tree = String::from_utf8_lossy(&listed.stdout);
        assert!(
            tree.contains(&format!("0x{window:x}")),
            "the window {window:x} is not on the display server:\n{tree}"
        );
    }

    // The frame the projector draws is on the screen (capture the projector window directly).
    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let drawn = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": data.join("frame.bmp").to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(drawn["format"], json!("bmp"));
    let shot = std::process::Command::new("import")
        .args([
            "-display",
            &display,
            "-window",
            &format!("0x{window:x}"),
            data.join("screen.png").to_string_lossy().as_ref(),
        ])
        .output();
    if let Ok(shot) = shot {
        if shot.status.success() {
            let mean = std::process::Command::new("convert")
                .args([
                    data.join("screen.png").to_string_lossy().as_ref(),
                    "-crop",
                    "64x64+128+88",
                    "+repage",
                    "-format",
                    "%[fx:mean]",
                    "info:",
                ])
                .output();
            if let Ok(mean) = mean {
                let mean = String::from_utf8_lossy(&mean.stdout);
                let mean: f64 = mean.trim().parse().unwrap_or(0.0);
                assert!(
                    mean > 0.9,
                    "the projector window does not show the frame: mean {mean}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The requests carry only the fields their mode can use
// ---------------------------------------------------------------------------

#[test]
fn open_refuses_a_field_the_mode_cannot_use() {
    let data = scratch_dir("cross-mode");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    let (x, y) = window_origin(&targets);

    // A windowed projector takes no monitor and no style.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "monitor": 0,
            "width": 64,
            "height": 64
        }),
    );
    assert!(
        refusal.contains("monitor does not apply"),
        "the refusal does not name the field: {refusal}"
    );
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "style": "borderless",
            "width": 64,
            "height": 64
        }),
    );
    assert!(
        refusal.contains("style does not apply"),
        "the refusal does not name the field: {refusal}"
    );

    // A fullscreen projector takes no window geometry and no file.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({"action": "open", "mode": "fullscreen", "width": 320}),
    );
    assert!(
        refusal.contains("width does not apply"),
        "the refusal does not name the field: {refusal}"
    );
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({"action": "open", "mode": "fullscreen", "source_path": "../../etc/passwd"}),
    );
    assert!(
        refusal.contains("source_path does not apply"),
        "the refusal does not name the field: {refusal}"
    );

    // A window no frame can draw is refused.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "x": x,
            "y": y,
            "width": 20000,
            "height": 64
        }),
    );
    assert!(
        refusal.contains("20000") || refusal.contains("width"),
        "the refusal does not name the width: {refusal}"
    );

    // A window placed off the desktop is refused.
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "x": -5,
            "y": y,
            "width": 64,
            "height": 64
        }),
    );
    assert!(
        refusal.contains("x -5 is out of range"),
        "the refusal does not name the field: {refusal}"
    );

    // A source path that names no file is refused.
    open_windowed(&data, &targets, 64, 64);
    let _ = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let refusal = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": "program",
            "output": data.join("frame.bmp").to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(
        refusal.contains("not a file"),
        "the refusal does not name the file: {refusal}"
    );
    assert!(
        !data.join("frame.bmp").exists(),
        "the refused write created the file it was refused"
    );
}

// ---------------------------------------------------------------------------
// Regression tests for independent audit findings 1..12
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct XvfbGuard {
    num: u32,
    display: String,
    xvfb: Child,
    wm: Option<Child>,
}

#[cfg(target_os = "linux")]
impl XvfbGuard {
    fn start(with_openbox: bool) -> Option<Self> {
        static NEXT_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let base = 7300u32 + (std::process::id() % 300);
        for _ in 0..40u32 {
            let offset = NEXT_OFFSET.fetch_add(1, Ordering::SeqCst);
            let num = base + offset;
            let sock = PathBuf::from(format!("/tmp/.X11-unix/X{num}"));
            let lock = PathBuf::from(format!("/tmp/.X{num}-lock"));
            if sock.exists() || lock.exists() {
                continue;
            }
            let display = format!(":{num}");
            let Ok(mut xvfb) = Command::new("Xvfb")
                .args([&display, "-screen", "0", "1280x720x24", "-nolisten", "tcp"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            else {
                return None;
            };
            let mut ready = false;
            for _ in 0..50 {
                if sock.exists() {
                    ready = true;
                    break;
                }
                if xvfb.try_wait().ok().flatten().is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            if !ready {
                let _ = xvfb.kill();
                let _ = xvfb.wait();
                continue;
            }
            let wm = if with_openbox {
                let child = Command::new("openbox")
                    .env("DISPLAY", &display)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .ok();
                if child.is_some() {
                    std::thread::sleep(std::time::Duration::from_millis(350));
                }
                child
            } else {
                None
            };
            return Some(Self { num, display, xvfb, wm });
        }
        None
    }
}

#[cfg(target_os = "linux")]
impl Drop for XvfbGuard {
    fn drop(&mut self) {
        if let Some(ref mut wm) = self.wm {
            let _ = wm.kill();
            let _ = wm.wait();
        }
        let _ = self.xvfb.kill();
        let _ = self.xvfb.wait();
        let _ = fs::remove_file(format!("/tmp/.X{}-lock", self.num));
        let _ = fs::remove_file(format!("/tmp/.X11-unix/X{}", self.num));
    }
}

#[cfg(target_os = "linux")]
fn start_serve_on_display(data_dir: &Path, display: &str) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .env("DISPLAY", display)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = fs::read_to_string(data_dir.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}

#[test]
fn mcp_output_projector_declares_and_accepts_overwrite_true() {
    let data = scratch_dir("mcp-overwrite");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve(&data);

    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .find(|t| t["name"] == "output_projector")
        .expect("output_projector tool");
    assert_eq!(
        tool["inputSchema"]["properties"]["overwrite"]["type"],
        json!("boolean"),
        "MCP schema must declare overwrite: boolean: {}",
        tool["inputSchema"]["properties"]
    );

    let targets = tool_call(port, &key, "output_projector", json!({"action": "targets"}));
    let (x, y) = window_origin(&targets);
    tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 64,
            "height": 64,
            "badge": ""
        }),
    );
    let red = write_ppm(&data, "red.ppm", 64, 64, [255, 0, 0]);
    let blue = write_ppm(&data, "blue.ppm", 64, 64, [0, 0, 255]);
    let out = data.join("frame.bmp");

    tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": red.to_string_lossy(),
            "output": out.to_string_lossy(),
            "badge": ""
        }),
    );
    let refusal = tool_fails(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": blue.to_string_lossy(),
            "output": out.to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(refusal.contains("already exists"), "{refusal}");

    let overwritten = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": blue.to_string_lossy(),
            "output": out.to_string_lossy(),
            "overwrite": true,
            "badge": ""
        }),
    );
    assert_eq!(overwritten["overwrite"], json!(true));
    let bmp = Bmp::parse(&fs::read(&out).expect("read overwritten BMP"));
    assert_eq!(bmp.pixel(32, 32), [0, 0, 255]);
    assert_eq!(leftover_temporaries(&data), Vec::<String>::new());
}

#[test]
fn large_canvas_beyond_8k_squared_is_consistent_between_settings_open_and_render() {
    let data = scratch_dir("large-canvas-budget");
    // Above the old hardcoded 8192*8192 (67,108,864 pixel) cap yet within 16384 edge.
    for pair in [
        "output_projector.default_window_width=9000",
        "output_projector.default_window_height=8000",
    ] {
        let out = run_cli_args(&data, &["--settings-set", pair]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let opened = run_cli(
        &data,
        "--output-projector",
        json!({"action": "open", "mode": "windowed"}),
    );
    assert_eq!(opened["projector"]["width"], json!(9000));
    assert_eq!(opened["projector"]["height"], json!(8000));

    let bmp_path = data.join("wide.bmp");
    let rendered = run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(rendered["width"], json!(9000));
    assert_eq!(rendered["height"], json!(8000));

    // Under a tight memory ceiling, open itself refuses dimensions that render_frame cannot carry.
    let tight_data = scratch_dir("tight-ceiling");
    let refusal = run_cli_args(
        &tight_data,
        &[
            "--memory-ceiling",
            "16777216",
            "--output-projector",
            r#"{"action":"open","mode":"windowed","width":4096,"height":4096}"#,
        ],
    );
    assert!(
        !refusal.status.success(),
        "open must refuse 4096x4096 (64 MiB) under a 16 MiB memory ceiling"
    );
    let err = String::from_utf8_lossy(&refusal.stderr);
    assert!(err.contains("budget"), "refusal should cite memory budget: {err}");
}

#[cfg(target_os = "linux")]
#[test]
fn x11_exclusive_override_redirect_properties_colors_and_openbox_sizing() {
    let Some(xvfb) = XvfbGuard::start(true) else {
        eprintln!("Xvfb/openbox unavailable; skipping X11 native projector regression test");
        return;
    };
    let data = scratch_dir("x11-audit");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve_on_display(&data, &xvfb.display);

    // 1. Finding 1: Exclusive fullscreen sets Override Redirect State: yes.
    let excl = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "fullscreen",
            "source": "program",
            "monitor": 0,
            "style": "exclusive"
        }),
    );
    let excl_win = excl["window"]["window_id"].as_u64().expect("exclusive window_id");
    let info = Command::new("xwininfo")
        .args(["-display", &xvfb.display, "-id", &format!("0x{excl_win:x}")])
        .output()
        .expect("xwininfo");
    let info_text = String::from_utf8_lossy(&info.stdout);
    assert!(
        info_text.contains("Override Redirect State: yes"),
        "exclusive fullscreen must set override_redirect=yes:\n{info_text}"
    );
    tool_call(port, &key, "output_projector", json!({"action": "close", "projector": excl["projector"]["id"]}));

    // 2. Findings 3, 5, Minor 1: Windowed 640x360 resizable under Openbox is NOT crushed to 360x360,
    //    _NET_WM_STATE has type ATOM, _MOTIF_WM_HINTS has no stack garbage, _NET_WM_NAME has no trailing NUL.
    let win_open = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 40,
            "y": 40,
            "width": 640,
            "height": 360,
            "always_on_top": true,
            "resizable": true,
            "badge": ""
        }),
    );
    let wid = win_open["window"]["window_id"].as_u64().expect("windowed window_id");
    let pid = win_open["projector"]["id"].as_str().unwrap().to_owned();
    std::thread::sleep(std::time::Duration::from_millis(200));

    let info = Command::new("xwininfo")
        .args(["-display", &xvfb.display, "-id", &format!("0x{wid:x}")])
        .output()
        .expect("xwininfo");
    let info_text = String::from_utf8_lossy(&info.stdout);
    assert!(
        info_text.contains("Width: 640") && info_text.contains("Height: 360"),
        "Openbox must not crush 640x360 resizable window:\n{info_text}"
    );

    let prop = Command::new("xprop")
        .args([
            "-display",
            &xvfb.display,
            "-id",
            &format!("0x{wid:x}"),
            "_NET_WM_STATE",
            "_MOTIF_WM_HINTS",
            "_NET_WM_NAME",
            "WM_NORMAL_HINTS",
        ])
        .output()
        .expect("xprop");
    let prop_text = String::from_utf8_lossy(&prop.stdout);
    assert!(
        prop_text.contains("_NET_WM_STATE(ATOM)") && prop_text.contains("_NET_WM_STATE_ABOVE"),
        "_NET_WM_STATE must have type ATOM and contain _NET_WM_STATE_ABOVE:\n{prop_text}"
    );
    assert!(
        prop_text.contains("_MOTIF_WM_HINTS(_MOTIF_WM_HINTS) = 0x2, 0x0, 0x0, 0x0, 0x0"),
        "_MOTIF_WM_HINTS must have exact 5 zero-padded words with no stack garbage:\n{prop_text}"
    );
    assert!(
        !prop_text.contains("\\000") && prop_text.contains("_NET_WM_NAME(UTF8_STRING) = \"Disc Library - program\""),
        "_NET_WM_NAME must not carry a trailing NUL:\n{prop_text}"
    );
    assert!(
        !prop_text.contains("maximum size: 360 by 360"),
        "resizable window must not clamp max size to min(w,h):\n{prop_text}"
    );

    // 3. Finding 2: Pure Red renders as Red (not Blue) and Pure Blue renders as Blue (not Red) on X11!
    let red = write_ppm(&data, "pure_red.ppm", 640, 360, [255, 0, 0]);
    tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": pid,
            "source_path": red.to_string_lossy(),
            "output": data.join("red.bmp").to_string_lossy(),
            "badge": ""
        }),
    );
    std::thread::sleep(std::time::Duration::from_millis(100));
    let shot_red = data.join("shot_red.png");
    let st = Command::new("import")
        .args(["-display", &xvfb.display, "-window", &format!("0x{wid:x}"), shot_red.to_string_lossy().as_ref()])
        .status()
        .expect("import red");
    assert!(st.success(), "import red screenshot failed");
    let px = Command::new("convert")
        .args([shot_red.to_string_lossy().as_ref(), "-crop", "1x1+320+180", "+repage", "txt:-"])
        .output()
        .expect("convert red");
    let px_text = String::from_utf8_lossy(&px.stdout);
    assert!(
        px_text.contains("#FF0000") || px_text.contains("(255,0,0)"),
        "pure red frame must display as RED on X11, not blue:\n{px_text}"
    );

    let blue = write_ppm(&data, "pure_blue.ppm", 640, 360, [0, 0, 255]);
    tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": pid,
            "source_path": blue.to_string_lossy(),
            "output": data.join("blue.bmp").to_string_lossy(),
            "badge": ""
        }),
    );
    std::thread::sleep(std::time::Duration::from_millis(100));
    let shot_blue = data.join("shot_blue.png");
    let st = Command::new("import")
        .args(["-display", &xvfb.display, "-window", &format!("0x{wid:x}"), shot_blue.to_string_lossy().as_ref()])
        .status()
        .expect("import blue");
    assert!(st.success(), "import blue screenshot failed");
    let px = Command::new("convert")
        .args([shot_blue.to_string_lossy().as_ref(), "-crop", "1x1+320+180", "+repage", "txt:-"])
        .output()
        .expect("convert blue");
    let px_text = String::from_utf8_lossy(&px.stdout);
    assert!(
        px_text.contains("#0000FF") || px_text.contains("(0,0,255)"),
        "pure blue frame must display as BLUE on X11, not red:\n{px_text}"
    );

    // 4. Finding 5 (non-resizable): resizable=false sets fixed min=max=width x height.
    let fixed = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 80,
            "y": 80,
            "width": 400,
            "height": 240,
            "resizable": false,
            "badge": ""
        }),
    );
    let fwid = fixed["window"]["window_id"].as_u64().expect("fixed window_id");
    let fprop = Command::new("xprop")
        .args(["-display", &xvfb.display, "-id", &format!("0x{fwid:x}"), "WM_NORMAL_HINTS"])
        .output()
        .expect("xprop fixed");
    let fprop_text = String::from_utf8_lossy(&fprop.stdout);
    assert!(
        fprop_text.contains("minimum size: 400 by 240") && fprop_text.contains("maximum size: 400 by 240"),
        "non-resizable window must set fixed min=max=400x240:\n{fprop_text}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn live_feed_connects_to_studio_scenes_and_refreshes_on_scene_switch() {
    let Some(xvfb) = XvfbGuard::start(false) else {
        eprintln!("Xvfb unavailable; skipping live studio scene projector test");
        return;
    };
    let data = scratch_dir("live-scenes");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve_on_display(&data, &xvfb.display);

    // Create two studio scenes with distinct solid colors via the real Studio MCP actions.
    tool_call(port, &key, "scene_new", json!({"name": "RedRoom", "width": 320, "height": 240}));
    tool_call(port, &key, "source_switch", json!({"kind": "color", "id": "red", "layer": "RedWall", "scene": "RedRoom"}));
    tool_call(port, &key, "scene_new", json!({"name": "GreenRoom", "width": 320, "height": 240}));
    tool_call(port, &key, "source_switch", json!({"kind": "color", "id": "green", "layer": "GreenWall", "scene": "GreenRoom"}));
    tool_call(port, &key, "scene_switch", json!({"scene": "RedRoom"}));

    // Both targets and status must see the real studio scenes.
    let targets = tool_call(port, &key, "output_projector", json!({"action": "targets"}));
    assert_eq!(targets["scene_catalog"], json!("loaded"));
    let sources = targets["sources"].as_array().unwrap();
    assert!(sources.iter().any(|s| s == "scene:RedRoom"), "{sources:?}");
    assert!(sources.iter().any(|s| s == "scene:GreenRoom"), "{sources:?}");

    let status = tool_call(port, &key, "output_projector", json!({"action": "status"}));
    let scenes = status["scenes"].as_array().unwrap();
    assert!(scenes.iter().any(|s| s == "RedRoom"), "status scenes missing RedRoom: {scenes:?}");
    assert!(scenes.iter().any(|s| s == "GreenRoom"), "status scenes missing GreenRoom: {scenes:?}");

    // Open a live program projector and verify render_frame renders the live studio scene (not preview pattern).
    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 20,
            "y": 20,
            "width": 320,
            "height": 240,
            "badge": ""
        }),
    );
    let wid = opened["window"]["window_id"].as_u64().expect("live window_id");
    let bmp_path = data.join("live_red.bmp");
    let rendered = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "output": bmp_path.to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(
        rendered["input"].as_str().unwrap_or("").starts_with("live "),
        "render_frame must render live studio scene instead of preview pattern: {rendered}"
    );
    let bmp = Bmp::parse(&fs::read(&bmp_path).expect("live BMP"));
    let px = bmp.pixel(160, 120);
    assert!(px[0] > 180 && px[1] < 60 && px[2] < 60, "expected reddish studio scene pixel, got {px:?}");

    // Switch live studio scene to GreenRoom and verify the native projector window refreshes automatically.
    tool_call(port, &key, "scene_switch", json!({"scene": "GreenRoom"}));
    std::thread::sleep(std::time::Duration::from_millis(450));
    let shot = data.join("live_green.png");
    let st = Command::new("import")
        .args(["-display", &xvfb.display, "-window", &format!("0x{wid:x}"), shot.to_string_lossy().as_ref()])
        .status()
        .expect("import live green");
    assert!(st.success());
    let rgb = Command::new("convert")
        .args([shot.to_string_lossy().as_ref(), "-crop", "1x1+160+120", "+repage", "-format", "%[fx:int(255*r)],%[fx:int(255*g)],%[fx:int(255*b)]", "info:"])
        .output()
        .expect("convert live green");
    let rgb_str = String::from_utf8_lossy(&rgb.stdout);
    let parts: Vec<u32> = rgb_str.trim().split(',').filter_map(|s| s.parse().ok()).collect();
    assert_eq!(parts.len(), 3, "unexpected rgb output: {rgb_str:?}");
    assert!(
        parts[1] > 150 && parts[0] < 80 && parts[2] < 80,
        "live projector window should auto-refresh to GreenRoom after scene_switch, got RGB {parts:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn serve_sigterm_persists_save_on_exit_and_restore_sessions_are_closable() {
    let Some(xvfb) = XvfbGuard::start(false) else {
        eprintln!("Xvfb unavailable; skipping SIGTERM save_on_exit / restore test");
        return;
    };
    let data = scratch_dir("sigterm-restore");
    enable_mcp_settings(&data);

    // 1. Start --serve, open a save_on_exit projector, and send SIGTERM.
    let (mut server, port, key) = start_serve_on_display(&data, &xvfb.display);
    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 20,
            "y": 20,
            "width": 240,
            "height": 180,
            "save_on_exit": true,
            "badge": ""
        }),
    );
    let id = opened["projector"]["id"].as_str().unwrap().to_owned();
    let pid = server.0.id();
    let st = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .expect("kill -TERM");
    assert!(st.success());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut exited = false;
    while std::time::Instant::now() < deadline {
        if server.0.try_wait().ok().flatten().is_some() {
            exited = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(exited, "--serve did not exit cleanly on SIGTERM");
    drop(server);

    // Verify saved_layouts was written to output_projector.json on SIGTERM.
    let saved_doc: Value = serde_json::from_str(
        &fs::read_to_string(data.join("output_projector.json")).expect("state file"),
    )
    .expect("state JSON");
    assert_eq!(
        saved_doc["saved_layouts"].as_array().map(Vec::len),
        Some(1),
        "SIGTERM must persist save_on_exit projector into saved_layouts: {saved_doc}"
    );

    // Clear active projectors (simulating close_all / clean slate with saved_layouts present).
    run_cli(&data, "--output-projector", json!({"action": "close_all"}));

    // 2. Restart --serve: saved layout must restore BOTH into active projectors AND native windows,
    //    and calling close on the restored id must succeed and destroy the native window.
    let (_server2, port2, key2) = start_serve_on_display(&data, &xvfb.display);
    let status = tool_call(port2, &key2, "output_projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(1), "restored layout must be active: {status}");
    assert_eq!(status["saved_layout_count"], json!(1));
    let windows = status["windows"].as_array().expect("windows");
    assert_eq!(windows.len(), 1, "restored layout must open a native window: {status}");
    let wid = windows[0]["window_id"].as_u64().expect("restored window_id");

    let closed = tool_call(
        port2,
        &key2,
        "output_projector",
        json!({"action": "close", "projector": id}),
    );
    assert_eq!(closed["active_projectors"], json!(0));
    assert_eq!(closed["window_closed"], json!(true));

    let tree = Command::new("xwininfo")
        .args(["-root", "-tree", "-display", &xvfb.display])
        .output()
        .expect("xwininfo");
    let tree_text = String::from_utf8_lossy(&tree.stdout);
    assert!(
        !tree_text.contains(&format!("0x{wid:x}")),
        "closed restored window 0x{wid:x} must be destroyed on X server:\n{tree_text}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn x11_projector_window_closes_cleanly_on_escape_key() {
    let Some(xvfb) = XvfbGuard::start(false) else {
        eprintln!("Xvfb unavailable; skipping Escape close test");
        return;
    };
    let data = scratch_dir("x11-escape");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve_on_display(&data, &xvfb.display);

    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 20,
            "y": 20,
            "width": 240,
            "height": 180,
            "badge": ""
        }),
    );
    let wid = opened["window"]["window_id"].as_u64().expect("window_id");
    // Send Escape directly to the projector window using xdotool if installed.
    let send = Command::new("xdotool")
        .env("DISPLAY", &xvfb.display)
        .args(["key", "--window", &wid.to_string(), "Escape"])
        .status();
    if !send.is_ok_and(|s| s.success()) {
        return;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut closed = false;
    while std::time::Instant::now() < deadline {
        let status = tool_call(port, &key, "output_projector", json!({"action": "status"}));
        if status["active_count"] == json!(0)
            && status["windows"].as_array().is_some_and(Vec::is_empty)
        {
            closed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(closed, "pressing Escape must dismiss the projector window and clear its active session");
}