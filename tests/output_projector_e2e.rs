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
#[cfg(unix)]
use std::os::unix::fs::symlink as file_link;
#[cfg(windows)]
use std::os::windows::fs::symlink_file as file_link;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(target_os = "linux")]
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

#[cfg(unix)]
fn file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
fn file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

/// A unique scratch directory in the system temp area so running tests never
/// dirties the git working tree.
fn scratch_dir(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join("disc-library-output-projector-e2e");
    fs::create_dir_all(&root).expect("the scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = root.join(format!("{tag}-{}-{stamp}-{id}", std::process::id()));
    fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use movie_rpc::*;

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
        let pixel_data_offset =
            u32::from_le_bytes(data[10..14].try_into().expect("the BMP pixel offset")) as usize;
        assert!(
            pixel_data_offset >= 54,
            "the BMP pixel data offset is too small"
        );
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
        assert!(
            x < self.width && y < self.height,
            "the pixel is off the bitmap"
        );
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
    assert!(
        result["displays"].is_array(),
        "the displays list is missing"
    );
}

#[test]
fn status_starts_empty_and_reports_builtin_settings() {
    let data = scratch_dir("status");
    let result = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(result["action"], json!("status"));
    assert_eq!(result["active_count"], json!(0));
    assert_eq!(result["saved_layout_count"], json!(0));
    assert_eq!(result["projectors"].as_array().expect("the list").len(), 0);
    assert_eq!(
        result["saved_layouts"].as_array().expect("the list").len(),
        0
    );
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
    for key in [
        "always_on_top",
        "save_projectors_on_exit",
        "hide_cursor",
        "preserve_aspect_ratio",
    ] {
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
        receipt["input"]
            .as_str()
            .expect("the input")
            .contains("white.ppm"),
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
    assert_eq!(
        &png[..8],
        b"\x89PNG\r\n\x1a\n",
        "the PNG signature is missing"
    );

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
    assert_eq!(defaults["default_window_width"]["value"], json!(320));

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

    // A save-on-exit open persists into saved_layouts when its process ends,
    // and explicitly closing it prunes it from saved_layouts so it does not
    // resurrect on future launches.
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
    let before_close = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(before_close["saved_layout_count"], json!(1));
    assert_eq!(before_close["saved_layouts"][0]["id"], json!("projector-2"));
    run_cli(
        &data,
        "--output-projector",
        json!({"action": "close", "projector": "projector-2"}),
    );
    let after_close = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(after_close["active_count"], json!(0));
    assert_eq!(after_close["saved_layout_count"], json!(0));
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
    assert_eq!(
        &data_bytes[4..8],
        b"ftyp",
        "the MP4 box signature is missing"
    );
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
    assert!(
        properties.contains_key("input"),
        "the input property is missing"
    );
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

    let closed = tool_call(
        port,
        &key,
        "output_projector",
        json!({"action": "close_all"}),
    );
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
        &[
            "--settings-set",
            "output_projector.default_window_width=1000000",
        ],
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
        &[
            "--settings-set",
            "output_projector.default_window_width=320",
        ],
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
    for edge in [
        "width",
        "height",
        "default_window_width",
        "default_window_height",
    ] {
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
    assert_eq!(
        monitor["minimum"],
        json!(0),
        "the monitor schema has no floor"
    );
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
    assert_eq!(Bmp::parse(&written).pixel(32, 32), [255, 255, 255]);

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
    let link_request = |output: &Path, overwrite: bool| {
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": overwrite,
            "badge": ""
        })
    };
    match file_symlink(&link_target, &link_path) {
        Ok(()) => {
            let dangling = data.join("dangling.bmp");
            file_symlink(&data.join("nowhere.bmp"), &dangling).expect("the link creates");
            for output in [&link_path, &dangling] {
                let refusal =
                    run_cli_failure(&data, "--output-projector", link_request(output, true));
                assert!(refusal.contains("symbolic link"), "{refusal}");
                assert!(fs::symlink_metadata(output)
                    .unwrap()
                    .file_type()
                    .is_symlink());
            }
            assert!(!data.join("nowhere.bmp").exists());
        }
        // ERROR_PRIVILEGE_NOT_HELD. A Windows account without symlink
        // privileges can still verify that replacing a hard link atomically
        // leaves the other name's bytes intact.
        #[cfg(windows)]
        Err(err)
            if err.raw_os_error() == Some(1314)
                || err.kind() == std::io::ErrorKind::PermissionDenied =>
        {
            // Without SeCreateSymbolicLinkPrivilege on Windows, exercise real
            // NTFS junction reparse points (both live and dangling), which require
            // no elevation and are rejected by the same link guard.
            let target_dir = data.join("junction-target");
            fs::create_dir_all(&target_dir).expect("target dir creates");
            let live_sentinel = target_dir.join("keep.txt");
            fs::write(&live_sentinel, b"the bytes that must survive").expect("sentinel writes");
            create_windows_junction(&link_path, &target_dir);
            let refusal =
                run_cli_failure(&data, "--output-projector", link_request(&link_path, true));
            assert!(
                refusal.contains("link"),
                "the refusal does not name the link: {refusal}"
            );
            assert_eq!(
                fs::read(&live_sentinel).expect("sentinel reads"),
                b"the bytes that must survive",
                "the refused write reached through the junction"
            );

            // Dangling junction (target removed after creation).
            let dangling = data.join("dangling.bmp");
            let doomed_dir = data.join("doomed-target");
            fs::create_dir_all(&doomed_dir).expect("doomed dir creates");
            create_windows_junction(&dangling, &doomed_dir);
            fs::remove_dir(&doomed_dir).expect("doomed dir removes");
            let refusal =
                run_cli_failure(&data, "--output-projector", link_request(&dangling, true));
            assert!(
                refusal.contains("link"),
                "the refusal does not name the dangling link: {refusal}"
            );
            let _ = fs::remove_dir(&link_path);
            let _ = fs::remove_dir(&dangling);

            // Also verify that replacing a hard link atomically leaves the other name's bytes intact.
            fs::hard_link(&link_target, &link_path).expect("the hard link creates");
            let refusal =
                run_cli_failure(&data, "--output-projector", link_request(&link_path, false));
            assert!(refusal.contains("already exists"), "{refusal}");
            run_cli(&data, "--output-projector", link_request(&link_path, true));
            assert_eq!(fs::read(&link_path).unwrap(), written);
        }
        Err(error) => panic!("cannot create the test link: {error}"),
    }
    assert_eq!(
        fs::read(&link_target).expect("the target reads"),
        b"the bytes that must survive",
        "the write reached through the link"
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

#[test]
fn render_frame_refuses_live_and_dangling_output_links() {
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    #[cfg(windows)]
    use std::os::windows::fs::symlink_file as symlink;
    let data = scratch_dir("link-write");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    open_windowed(&data, &targets, 64, 64);
    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);

    // A link is not a file to write over.
    let link_path = data.join("link.bmp");
    let link_target = data.join("link-target.bmp");
    fs::write(&link_target, b"the bytes that must survive").expect("the target writes");
    if let Err(error) = symlink(&link_target, &link_path) {
        #[cfg(windows)]
        if error.raw_os_error() == Some(1314) {
            eprintln!("File link test requires the symbolic-link privilege on this host: {error}");
            return;
        }
        panic!("the link could not be created: {error}");
    }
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
    symlink(data.join("nowhere.bmp"), &dangling).expect("the link creates");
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
    assert_eq!(
        leftover_temporaries(&data),
        Vec::<String>::new(),
        "a refused link write left a temporary file behind"
    );
}

// ---------------------------------------------------------------------------
// The projector owns a window on the display server
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn create_windows_junction(link: &std::path::Path, target_dir: &std::path::Path) {
    let status = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target_dir)
        .status()
        .expect("mklink /J launches");
    assert!(status.success(), "mklink /J failed with {status}");
}

#[cfg(target_os = "linux")]
#[test]
fn the_server_owns_a_native_projector_window() {
    // The projector window is a real window on the display server, and the
    // frame the projector draws reaches the screen with accurate RGB colors.
    let _xvfb = XvfbGuard::start(false);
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
    let data = scratch_dir("native-window");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve_on_display(&data, &display);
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
        .unwrap_or_else(|| panic!("the display server returned no window on {display}: {opened}"));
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
    #[cfg(windows)]
    assert!(disc_os_ffi::platform_win::get_window_rect(window as isize).is_some());
    #[cfg(target_os = "linux")]
    let listed = std::process::Command::new("xwininfo")
        .args(["-root", "-tree", "-display", &display])
        .output();
    #[cfg(target_os = "linux")]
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
    let bmp = Bmp::parse(&fs::read(data.join("frame.bmp")).unwrap());
    assert_eq!(bmp.pixel(160, 120), [255, 255, 255]);
    #[cfg(target_os = "linux")]
    {
        let region = read_x11_window_rgb(&display, window, 128, 88, 64, 64);
        let sum: u64 = region
            .iter()
            .map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
            .sum();
        let mean = sum as f64 / ((region.len() * 3) as f64 * 255.0);
        assert!(
            mean > 0.9,
            "the projector window does not show the frame: mean {mean}"
        );
    }
}

#[cfg(windows)]
#[test]
fn the_server_draws_into_a_windows_projector_window() {
    let data = scratch_dir("windows-window");
    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve(&data);
    let opened = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "open", "mode": "windowed", "source": "program",
            "x": 40, "y": 30, "width": 320, "height": 240, "badge": ""
        }),
    );
    let window = opened["window"]["window_id"]
        .as_u64()
        .expect("the native window has an identifier");
    assert!(window > 0 && opened["window"]["native"] == true);
    assert_eq!(opened["window"]["shown"], true, "{opened}");

    let source = write_ppm(&data, "white.ppm", 64, 64, [255, 255, 255]);
    let drawn = tool_call(
        port,
        &key,
        "output_projector",
        json!({
            "action": "render_frame", "projector": "projector-0",
            "source_path": source.to_string_lossy(),
            "output": data.join("frame.bmp").to_string_lossy(), "badge": ""
        }),
    );
    assert_eq!(drawn["format"], json!("bmp"));
    let pixel =
        read_windows_window_rgb(window, 160, 120).expect("the window framebuffer is readable");
    assert!(
        pixel.iter().all(|channel| *channel > 230),
        "window pixel: {pixel:?}"
    );
    // Check the surrounding image as well as the center pixel.
    let mut bgra = vec![0; 320 * 240 * 4];
    disc_os_ffi::capture_win::capture_window_bgra(window as isize, 320, 240, &mut bgra)
        .expect("read the projector client area");
    let sum: u64 = bgra
        .chunks_exact(320 * 4)
        .skip(88)
        .take(64)
        .flat_map(|row| row.chunks_exact(4).skip(128).take(64))
        .map(|pixel| u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]))
        .sum();
    let mean = sum as f64 / (64.0 * 64.0 * 3.0 * 255.0);
    assert!(
        mean > 0.9,
        "the projector window does not show the frame: mean {mean}"
    );
}

#[cfg(windows)]
fn read_windows_window_rgb(window_id: u64, x: i32, y: i32) -> Option<[u8; 3]> {
    use std::ffi::c_void;
    #[link(name = "user32")]
    extern "system" {
        fn GetDC(window: *mut c_void) -> *mut c_void;
        fn ReleaseDC(window: *mut c_void, dc: *mut c_void) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn GetPixel(dc: *mut c_void, x: i32, y: i32) -> u32;
    }
    let window = window_id as usize as *mut c_void;
    // SAFETY: The server returned this live window handle. The DC is released
    // before returning, including when the sampled pixel is unavailable.
    unsafe {
        let dc = GetDC(window);
        if dc.is_null() {
            return None;
        }
        let color = GetPixel(dc, x, y);
        ReleaseDC(window, dc);
        (color != u32::MAX).then_some([color as u8, (color >> 8) as u8, (color >> 16) as u8])
    }
}

#[cfg(target_os = "linux")]
fn read_x11_window_rgb(
    display: &str,
    window_id: u64,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Vec<[u8; 3]> {
    use disc_os_ffi::platform_linux as x11;
    x11::init_threads();
    let cs_disp = x11::make_cstring(display);
    let d = x11::safe_XOpenDisplay(cs_disp.as_ptr() as x11::P);
    assert!(!d.is_null(), "XOpenDisplay failed on {display}");
    x11::safe_XSync(d, 0);
    let pixels = x11::safe_read_drawable_rgb(d, window_id as x11::H, x, y, width, height);
    x11::safe_XCloseDisplay(d);
    pixels.unwrap_or_else(|| {
        panic!("native X11 XGetImage failed for display={display} window=0x{window_id:x} ({x},{y} {width}x{height})")
    })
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
        use disc_os_ffi::platform_linux as x11;
        x11::init_threads();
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
                .args([
                    &display,
                    "-screen",
                    "0",
                    "1280x720x24",
                    "-nolisten",
                    "tcp",
                    "-noreset",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            else {
                return None;
            };
            let mut ready = false;
            let name = x11::make_cstring(&display);
            for _ in 0..50 {
                if sock.exists() {
                    // A listening socket can precede display initialization.
                    // Wait for a real protocol round trip before server startup.
                    let connection = x11::safe_XOpenDisplay(name.as_ptr() as x11::P);
                    if !connection.is_null() {
                        x11::safe_XSync(connection, 0);
                        x11::safe_XCloseDisplay(connection);
                        ready = true;
                        break;
                    }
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
            return Some(Self {
                num,
                display,
                xvfb,
                wm,
            });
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
    let key = fs::read_to_string(data_dir.join("server.key"))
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
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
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

    // Under a tight configured memory_budget ceiling (16 MiB), open refuses dimensions
    // exceeding the budget, permits dimensions within budget, and --yolo lifts the ceiling.
    let tight_data = scratch_dir("tight-ceiling");
    let configured = run_cli(
        &tight_data,
        "--memory-budget",
        json!({"action": "configure", "ceiling_bytes": 16_777_216}),
    );
    assert_eq!(
        configured["ceiling_system"],
        json!(16_777_216),
        "memory_budget configure must apply the 16 MiB ceiling: {configured}"
    );
    assert_eq!(
        configured["status"]["system_ceiling"],
        json!(16_777_216),
        "memory_budget status must reflect the 16 MiB ceiling: {configured}"
    );
    let refusal = run_cli_failure(
        &tight_data,
        "--output-projector",
        json!({"action": "open", "mode": "windowed", "width": 4096, "height": 4096}),
    );
    assert!(
        refusal.contains("exceeding the 16777216-byte memory budget"),
        "refusal must cite the exact 16 MiB memory budget: {refusal}"
    );

    let in_budget = run_cli(
        &tight_data,
        "--output-projector",
        json!({"action": "open", "mode": "windowed", "width": 1000, "height": 1000}),
    );
    assert_eq!(in_budget["projector"]["width"], json!(1000));
    assert_eq!(in_budget["projector"]["height"], json!(1000));

    let yolo_out = run_cli_args(
        &tight_data,
        &[
            "--yolo",
            "--output-projector",
            r#"{"action":"open","mode":"windowed","width":4096,"height":4096}"#,
        ],
    );
    assert!(
        yolo_out.status.success(),
        "--yolo must lift the 16 MiB ceiling for 4096x4096: {}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_out.stdout).expect("yolo open JSON");
    assert_eq!(yolo_json["projector"]["width"], json!(4096));
    assert_eq!(yolo_json["projector"]["height"], json!(4096));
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
    let excl_win = excl["window"]["window_id"]
        .as_u64()
        .expect("exclusive window_id");
    let info = Command::new("xwininfo")
        .args(["-display", &xvfb.display, "-id", &format!("0x{excl_win:x}")])
        .output()
        .expect("xwininfo");
    let info_text = String::from_utf8_lossy(&info.stdout);
    assert!(
        info_text.contains("Override Redirect State: yes"),
        "exclusive fullscreen must set override_redirect=yes:\n{info_text}"
    );
    tool_call(
        port,
        &key,
        "output_projector",
        json!({"action": "close", "projector": excl["projector"]["id"]}),
    );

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
    let wid = win_open["window"]["window_id"]
        .as_u64()
        .expect("windowed window_id");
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
        !prop_text.contains("\\000")
            && prop_text.contains("_NET_WM_NAME(UTF8_STRING) = \"Disc Library - program\""),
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
    let px = read_x11_window_rgb(&xvfb.display, wid, 320, 180, 1, 1)[0];
    assert_eq!(
        px,
        [255, 0, 0],
        "pure red frame must display as RED on X11, not blue: got {px:?}"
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
    let px = read_x11_window_rgb(&xvfb.display, wid, 320, 180, 1, 1)[0];
    assert_eq!(
        px,
        [0, 0, 255],
        "pure blue frame must display as BLUE on X11, not red: got {px:?}"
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
    let fwid = fixed["window"]["window_id"]
        .as_u64()
        .expect("fixed window_id");
    let fprop = Command::new("xprop")
        .args([
            "-display",
            &xvfb.display,
            "-id",
            &format!("0x{fwid:x}"),
            "WM_NORMAL_HINTS",
        ])
        .output()
        .expect("xprop fixed");
    let fprop_text = String::from_utf8_lossy(&fprop.stdout);
    assert!(
        fprop_text.contains("minimum size: 400 by 240")
            && fprop_text.contains("maximum size: 400 by 240"),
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
    tool_call(
        port,
        &key,
        "scene_new",
        json!({"name": "RedRoom", "width": 320, "height": 240}),
    );
    tool_call(
        port,
        &key,
        "source_switch",
        json!({"kind": "color", "id": "red", "layer": "RedWall", "scene": "RedRoom"}),
    );
    tool_call(
        port,
        &key,
        "scene_new",
        json!({"name": "GreenRoom", "width": 320, "height": 240}),
    );
    tool_call(
        port,
        &key,
        "source_switch",
        json!({"kind": "color", "id": "green", "layer": "GreenWall", "scene": "GreenRoom"}),
    );
    tool_call(port, &key, "scene_switch", json!({"scene": "RedRoom"}));

    // Both targets and status must see the real studio scenes.
    let targets = tool_call(port, &key, "output_projector", json!({"action": "targets"}));
    assert_eq!(targets["scene_catalog"], json!("loaded"));
    let sources = targets["sources"].as_array().unwrap();
    assert!(sources.iter().any(|s| s == "scene:RedRoom"), "{sources:?}");
    assert!(
        sources.iter().any(|s| s == "scene:GreenRoom"),
        "{sources:?}"
    );

    let status = tool_call(port, &key, "output_projector", json!({"action": "status"}));
    let scenes = status["scenes"].as_array().unwrap();
    assert!(
        scenes.iter().any(|s| s == "RedRoom"),
        "status scenes missing RedRoom: {scenes:?}"
    );
    assert!(
        scenes.iter().any(|s| s == "GreenRoom"),
        "status scenes missing GreenRoom: {scenes:?}"
    );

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
    let wid = opened["window"]["window_id"]
        .as_u64()
        .expect("live window_id");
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
        rendered["input"]
            .as_str()
            .unwrap_or("")
            .starts_with("live "),
        "render_frame must render live studio scene instead of preview pattern: {rendered}"
    );
    let bmp = Bmp::parse(&fs::read(&bmp_path).expect("live BMP"));
    let px = bmp.pixel(160, 120);
    assert!(
        px[0] > 180 && px[1] < 60 && px[2] < 60,
        "expected reddish studio scene pixel, got {px:?}"
    );

    // Switch live studio scene to GreenRoom and verify the native projector window refreshes automatically.
    tool_call(port, &key, "scene_switch", json!({"scene": "GreenRoom"}));
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(800);
    let mut parts = [0u8; 3];
    while std::time::Instant::now() < deadline {
        parts = read_x11_window_rgb(&xvfb.display, wid, 160, 120, 1, 1)[0];
        if parts[1] > 150 && parts[0] < 80 && parts[2] < 80 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        parts[1] > 150 && parts[0] < 80 && parts[2] < 80,
        "live projector window should auto-refresh to GreenRoom after scene_switch, got RGB {parts:?}"
    );
}

#[cfg(target_os = "linux")]
fn stop_serve_sigterm(mut server: ChildGuard) {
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
}

#[cfg(target_os = "linux")]
#[test]
fn serve_sigterm_persists_save_on_exit_and_closed_restored_sessions_stay_closed() {
    let Some(xvfb) = XvfbGuard::start(false) else {
        eprintln!("Xvfb unavailable; skipping SIGTERM save_on_exit / restore test");
        return;
    };
    let data = scratch_dir("sigterm-restore");
    enable_mcp_settings(&data);

    // Launch #1: open two save_on_exit projectors + one transient projector, then SIGTERM.
    let (server1, port1, key1) = start_serve_on_display(&data, &xvfb.display);
    let opened0 = tool_call(
        port1,
        &key1,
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
    let id0 = opened0["projector"]["id"].as_str().unwrap().to_owned();
    let opened1 = tool_call(
        port1,
        &key1,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "preview",
            "x": 280,
            "y": 20,
            "width": 240,
            "height": 180,
            "save_on_exit": true,
            "badge": ""
        }),
    );
    let id1 = opened1["projector"]["id"].as_str().unwrap().to_owned();
    let _transient = tool_call(
        port1,
        &key1,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": 20,
            "y": 220,
            "width": 200,
            "height": 120,
            "save_on_exit": false,
            "badge": ""
        }),
    );
    stop_serve_sigterm(server1);

    // Verify saved_layouts persisted only the two save_on_exit projectors on SIGTERM.
    let saved_doc: Value = serde_json::from_str(
        &fs::read_to_string(data.join("output_projector.json")).expect("state file"),
    )
    .expect("state JSON");
    assert_eq!(
        saved_doc["saved_layouts"].as_array().map(Vec::len),
        Some(2),
        "SIGTERM must persist exactly the two save_on_exit projectors: {saved_doc}"
    );

    // Launch #2: only the two saved layouts restore (not the transient projector);
    // explicitly closing id0 destroys its window and prunes it from saved_layouts.
    let (server2, port2, key2) = start_serve_on_display(&data, &xvfb.display);
    let status2 = tool_call(
        port2,
        &key2,
        "output_projector",
        json!({"action": "status"}),
    );
    assert_eq!(
        status2["active_count"],
        json!(2),
        "restored layouts must be active: {status2}"
    );
    assert_eq!(status2["saved_layout_count"], json!(2));
    let windows2 = status2["windows"].as_array().expect("windows");
    assert_eq!(
        windows2.len(),
        2,
        "restored layouts must open native windows: {status2}"
    );
    let wid0 = windows2
        .iter()
        .find(|w| w["projector"] == id0)
        .and_then(|w| w["window_id"].as_u64())
        .expect("restored window_id for id0");

    let closed0 = tool_call(
        port2,
        &key2,
        "output_projector",
        json!({"action": "close", "projector": id0}),
    );
    assert_eq!(closed0["active_projectors"], json!(1));
    assert_eq!(closed0["window_closed"], json!(true));

    let tree = Command::new("xwininfo")
        .args(["-root", "-tree", "-display", &xvfb.display])
        .output()
        .expect("xwininfo");
    let tree_text = String::from_utf8_lossy(&tree.stdout);
    assert!(
        !tree_text.contains(&format!("0x{wid0:x}")),
        "closed restored window 0x{wid0:x} must be destroyed on X server:\n{tree_text}"
    );
    stop_serve_sigterm(server2);

    // Launch #3: ONLY id1 restores; closed id0 must NOT resurrect.
    // Close id1 as well and SIGTERM.
    let (server3, port3, key3) = start_serve_on_display(&data, &xvfb.display);
    let status3 = tool_call(
        port3,
        &key3,
        "output_projector",
        json!({"action": "status"}),
    );
    assert_eq!(
        status3["active_count"],
        json!(1),
        "closed id0 must not resurrect on Launch #3: {status3}"
    );
    assert_eq!(status3["saved_layout_count"], json!(1));
    assert_eq!(status3["projectors"][0]["id"], json!(id1));
    let windows3 = status3["windows"].as_array().expect("windows3");
    assert_eq!(
        windows3.len(),
        1,
        "only id1 native window may open on Launch #3: {status3}"
    );
    let closed1 = tool_call(
        port3,
        &key3,
        "output_projector",
        json!({"action": "close", "projector": id1}),
    );
    assert_eq!(closed1["active_projectors"], json!(0));
    assert_eq!(closed1["window_closed"], json!(true));
    stop_serve_sigterm(server3);

    // Launch #4: with all saved projectors closed, zero projectors and zero windows open.
    let (server4, port4, key4) = start_serve_on_display(&data, &xvfb.display);
    let status4 = tool_call(
        port4,
        &key4,
        "output_projector",
        json!({"action": "status"}),
    );
    assert_eq!(
        status4["active_count"],
        json!(0),
        "all closed restored projectors must stay closed on Launch #4: {status4}"
    );
    assert_eq!(status4["saved_layout_count"], json!(0));
    assert_eq!(
        status4["windows"].as_array().map(Vec::len),
        Some(0),
        "zero native windows may resurrect on Launch #4: {status4}"
    );
    stop_serve_sigterm(server4);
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
    assert!(
        closed,
        "pressing Escape must dismiss the projector window and clear its active session"
    );
}

// ---------------------------------------------------------------------------
// P0 PNG/BMP decoder round-trip & operations.dzv3 merge parity regressions
// ---------------------------------------------------------------------------

fn crc32_png(kind: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in kind.iter().chain(payload.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32_zlib(bytes: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32_png(kind, payload).to_be_bytes());
}

fn paeth(left: u8, up: u8, up_left: u8) -> u8 {
    let (a, b, c) = (i32::from(left), i32::from(up), i32::from(up_left));
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        left
    } else if pb <= pc {
        up
    } else {
        up_left
    }
}

struct ZlibBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u8,
}

impl ZlibBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        }
    }

    fn push_lsb(&mut self, val: u32, bits: usize) {
        for i in 0..bits {
            self.cur |= (((val >> i) & 1) as u8) << self.used;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
    }

    fn push_msb(&mut self, val: u32, bits: usize) {
        for i in (0..bits).rev() {
            self.cur |= (((val >> i) & 1) as u8) << self.used;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

fn zlib_fixed_encode(raw: &[u8]) -> Vec<u8> {
    let mut w = ZlibBitWriter::new();
    w.push_lsb(1, 1); // BFINAL
    w.push_lsb(1, 2); // BTYPE = fixed Huffman
    for &b in raw {
        let sym = u32::from(b);
        if sym <= 143 {
            w.push_msb(0x30 + sym, 8);
        } else {
            w.push_msb(0x190 + (sym - 144), 9);
        }
    }
    w.push_msb(0, 7); // symbol 256 (EOB)
    let bytes = w.finish();
    let mut z = Vec::with_capacity(2 + bytes.len() + 4);
    z.extend_from_slice(&[0x78, 0x9c]);
    z.extend_from_slice(&bytes);
    z.extend_from_slice(&adler32_zlib(raw).to_be_bytes());
    z
}

fn build_filtered_png(
    w: u32,
    h: u32,
    color: u8,
    palette: Option<&[u8]>,
    rows: &[Vec<u8>],
    bpp: usize,
) -> Vec<u8> {
    let mut raw = Vec::new();
    let zero = vec![0u8; rows[0].len()];
    for (y, row) in rows.iter().enumerate() {
        let filter = (y % 5) as u8;
        let prev = if y == 0 { &zero[..] } else { &rows[y - 1][..] };
        raw.push(filter);
        for x in 0..row.len() {
            let left = if x >= bpp { row[x - bpp] } else { 0 };
            let up = prev[x];
            let up_left = if x >= bpp { prev[x - bpp] } else { 0 };
            let pred = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                _ => paeth(left, up, up_left),
            };
            raw.push(row[x].wrapping_sub(pred));
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, color, 0, 0, 0]);
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    if let Some(plte) = palette {
        write_png_chunk(&mut out, b"PLTE", plte);
    }
    write_png_chunk(&mut out, b"IDAT", &zlib_fixed_encode(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn png_and_bmp_input_roundtrip_and_all_filters_preserve_exact_pixels() {
    let data = scratch_dir("png-bmp-roundtrip");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    open_windowed(&data, &targets, 160, 90);

    // 1. Self-emitted pure-red BMP fed back into render_frame must keep (255, 0, 0) everywhere
    //    (catches the bfOffBits 40-vs-54 bug that shifted red -> green and injected header garbage).
    let red_ppm = write_ppm(&data, "red.ppm", 160, 90, [255, 0, 0]);
    let emitted_bmp = data.join("emitted.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": red_ppm.to_string_lossy(),
            "output": emitted_bmp.to_string_lossy(),
            "badge": ""
        }),
    );
    let roundtrip_bmp = data.join("roundtrip_from_bmp.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": emitted_bmp.to_string_lossy(),
            "output": roundtrip_bmp.to_string_lossy(),
            "badge": ""
        }),
    );
    let bmp_rt = Bmp::parse(&fs::read(&roundtrip_bmp).expect("read BMP roundtrip"));
    for (x, y) in [(0, 89), (1, 89), (159, 89), (80, 45), (0, 0), (159, 0)] {
        assert_eq!(
            bmp_rt.pixel(x, y),
            [255, 0, 0],
            "BMP round-trip corrupted pixel ({x},{y})"
        );
    }

    // 2. Self-emitted PNG fed back into render_frame must decode cleanly and keep exact pixels.
    let emitted_png = data.join("emitted.png");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": red_ppm.to_string_lossy(),
            "output": emitted_png.to_string_lossy(),
            "badge": ""
        }),
    );
    let from_self_png = data.join("from_self_png.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": emitted_png.to_string_lossy(),
            "output": from_self_png.to_string_lossy(),
            "badge": ""
        }),
    );
    let png_rt = Bmp::parse(&fs::read(&from_self_png).expect("read PNG roundtrip"));
    for (x, y) in [(0, 0), (80, 45), (0, 89), (159, 89)] {
        assert_eq!(
            png_rt.pixel(x, y),
            [255, 0, 0],
            "self-emitted PNG round-trip corrupted pixel ({x},{y})"
        );
    }

    // 3. Multi-block stored PNG (> 65535 raw bytes: 200x160 RGB = 96160 raw bytes) round-trips cleanly.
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
            "width": 200,
            "height": 160,
            "badge": ""
        }),
    );
    let big_ppm = write_ppm(&data, "big_blue.ppm", 200, 160, [16, 64, 240]);
    let big_png = data.join("big_blue.png");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-1",
            "source_path": big_ppm.to_string_lossy(),
            "output": big_png.to_string_lossy(),
            "badge": ""
        }),
    );
    let big_rt = data.join("big_blue_rt.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-1",
            "source_path": big_png.to_string_lossy(),
            "output": big_rt.to_string_lossy(),
            "badge": ""
        }),
    );
    let big_bmp = Bmp::parse(&fs::read(&big_rt).expect("read multi-block PNG roundtrip"));
    assert_eq!(big_bmp.pixel(0, 0), [16, 64, 240]);
    assert_eq!(big_bmp.pixel(199, 159), [16, 64, 240]);

    // 4. Compressed zlib PNGs covering RGB, RGBA, Grayscale, Palette, and all 5 row filters (0..=4).
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 10,
            "height": 10,
            "badge": ""
        }),
    );
    let mut rgb_rows = Vec::new();
    for ry in 0..10u32 {
        let mut row = Vec::new();
        for rx in 0..10u32 {
            row.extend_from_slice(&[
                ((rx * 25 + ry * 7) & 0xFF) as u8,
                ((ry * 23 + 30) & 0xFF) as u8,
                (((rx * 11) ^ (ry * 17)) & 0xFF) as u8,
            ]);
        }
        rgb_rows.push(row);
    }
    let rgb_png_path = data.join("filters_rgb.png");
    fs::write(
        &rgb_png_path,
        build_filtered_png(10, 10, 2, None, &rgb_rows, 3),
    )
    .unwrap();
    let rgb_out = data.join("filters_rgb.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-2",
            "source_path": rgb_png_path.to_string_lossy(),
            "output": rgb_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let rgb_bmp = Bmp::parse(&fs::read(&rgb_out).unwrap());
    for ry in 0..10u32 {
        for rx in 0..10u32 {
            let i = rx as usize * 3;
            assert_eq!(
                rgb_bmp.pixel(rx, ry),
                [
                    rgb_rows[ry as usize][i],
                    rgb_rows[ry as usize][i + 1],
                    rgb_rows[ry as usize][i + 2]
                ],
                "filtered RGB PNG mismatch at ({rx},{ry})"
            );
        }
    }

    // RGBA (color=6) + Grayscale (color=0) + Palette (color=3) with all 5 filters.
    let rgba_rows: Vec<Vec<u8>> = (0..10u32)
        .map(|ry| {
            (0..10u32)
                .flat_map(|rx| {
                    [
                        ((rx * 20) & 0xFF) as u8,
                        ((ry * 20) & 0xFF) as u8,
                        180u8,
                        255u8,
                    ]
                })
                .collect()
        })
        .collect();
    let rgba_png = data.join("filters_rgba.png");
    fs::write(
        &rgba_png,
        build_filtered_png(10, 10, 6, None, &rgba_rows, 4),
    )
    .unwrap();
    let rgba_out = data.join("filters_rgba.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-2",
            "source_path": rgba_png.to_string_lossy(),
            "output": rgba_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let rgba_bmp = Bmp::parse(&fs::read(&rgba_out).unwrap());
    assert_eq!(rgba_bmp.pixel(4, 7), [80, 140, 180]);

    let gray_rows: Vec<Vec<u8>> = (0..10u32)
        .map(|ry| (0..10u32).map(|rx| (rx * 10 + ry * 12) as u8).collect())
        .collect();
    let gray_png = data.join("filters_gray.png");
    fs::write(
        &gray_png,
        build_filtered_png(10, 10, 0, None, &gray_rows, 1),
    )
    .unwrap();
    let gray_out = data.join("filters_gray.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-2",
            "source_path": gray_png.to_string_lossy(),
            "output": gray_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let gray_bmp = Bmp::parse(&fs::read(&gray_out).unwrap());
    assert_eq!(gray_bmp.pixel(3, 4), [78, 78, 78]);

    let palette = [220u8, 40, 20, 30, 200, 50, 40, 60, 230];
    let pal_rows: Vec<Vec<u8>> = (0..10u32)
        .map(|ry| (0..10u32).map(|rx| ((rx + ry) % 3) as u8).collect())
        .collect();
    let pal_png = data.join("filters_pal.png");
    fs::write(
        &pal_png,
        build_filtered_png(10, 10, 3, Some(&palette), &pal_rows, 1),
    )
    .unwrap();
    let pal_out = data.join("filters_pal.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-2",
            "source_path": pal_png.to_string_lossy(),
            "output": pal_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let pal_bmp = Bmp::parse(&fs::read(&pal_out).unwrap());
    assert_eq!(pal_bmp.pixel(0, 0), [220, 40, 20]);
    assert_eq!(pal_bmp.pixel(1, 0), [30, 200, 50]);
    assert_eq!(pal_bmp.pixel(2, 0), [40, 60, 230]);

    // 5. Live studio MediaFile PNG layer decodes through decode_picture_for_feed with exact pixels.
    let feed_data = scratch_dir("png-media-layer");
    enable_mcp_settings(&feed_data);
    let (_feed_server, feed_port, feed_key) = start_serve(&feed_data);
    let media_ppm = write_ppm(&feed_data, "cyan.ppm", 64, 64, [0, 220, 240]);
    let feed_targets = tool_call(
        feed_port,
        &feed_key,
        "output_projector",
        json!({"action": "targets"}),
    );
    let (fx, fy) = window_origin(&feed_targets);
    tool_call(
        feed_port,
        &feed_key,
        "output_projector",
        json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": fx,
            "y": fy,
            "width": 64,
            "height": 64,
            "badge": ""
        }),
    );
    let media_png = feed_data.join("cyan_layer.png");
    tool_call(
        feed_port,
        &feed_key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": media_ppm.to_string_lossy(),
            "output": media_png.to_string_lossy(),
            "badge": ""
        }),
    );
    tool_call(
        feed_port,
        &feed_key,
        "scene_new",
        json!({"name": "PngStage", "width": 64, "height": 64}),
    );
    tool_call(
        feed_port,
        &feed_key,
        "source_switch",
        json!({
            "kind": "media",
            "id": media_png.to_string_lossy(),
            "layer": "PngPlate",
            "scene": "PngStage"
        }),
    );
    tool_call(
        feed_port,
        &feed_key,
        "scene_switch",
        json!({"scene": "PngStage"}),
    );
    let live_out = feed_data.join("live_png_layer.bmp");
    let live_receipt = tool_call(
        feed_port,
        &feed_key,
        "output_projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source": "program",
            "output": live_out.to_string_lossy(),
            "badge": ""
        }),
    );
    assert_eq!(live_receipt["input"], json!("live program"));
    let live_bmp = Bmp::parse(&fs::read(&live_out).unwrap());
    assert_eq!(live_bmp.pixel(32, 32), [0, 220, 240]);
}

#[test]
fn badge_text_renders_unmirrored_in_exported_bmp() {
    let data = scratch_dir("badge-orientation");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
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
            "width": 128,
            "height": 64,
            "badge": ""
        }),
    );
    let black_ppm = write_ppm(&data, "black.ppm", 128, 64, [0, 0, 0]);
    let out_bmp = data.join("badge_lf.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": black_ppm.to_string_lossy(),
            "output": out_bmp.to_string_lossy(),
            "badge": "LF/"
        }),
    );
    let bmp = Bmp::parse(&fs::read(&out_bmp).expect("read rendered badge BMP"));
    let glyph_rows = |glyph_idx: u32| -> Vec<String> {
        (0..7u32)
            .map(|row| {
                (0..5u32)
                    .map(|col| {
                        let px = bmp.pixel(14 + (glyph_idx * 6 + col) * 2, 14 + row * 2);
                        if px == [255, 255, 255] {
                            '#'
                        } else {
                            '.'
                        }
                    })
                    .collect::<String>()
            })
            .collect()
    };
    assert_eq!(
        glyph_rows(0),
        vec!["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
        "BMP badge 'L' must not be horizontally mirrored"
    );
    assert_eq!(
        glyph_rows(1),
        vec!["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
        "BMP badge 'F' must not be horizontally mirrored"
    );
    assert_eq!(
        glyph_rows(2),
        vec!["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
        "BMP badge '/' must slant top-right to bottom-left"
    );
}

#[test]
fn configure_ignores_prior_user_overrides_and_env_overrides() {
    let data = scratch_dir("configure-isolation");

    // 1. Empty configure fails before any UserOverride exists.
    let err = run_cli_failure(&data, "--output-projector", json!({"action": "configure"}));
    assert!(
        err.contains("configure requires at least one output_projector setting"),
        "expected empty configure refusal, got: {err}"
    );

    // 2. Persist one UserOverride (`default_mode = "windowed"`).
    let first = run_cli(
        &data,
        "--output-projector",
        json!({"action": "configure", "default_mode": "windowed"}),
    );
    assert_eq!(first["saved"], json!(["output_projector.default_mode"]));

    // 3. Empty configure MUST STILL FAIL after a prior UserOverride exists.
    let err_after = run_cli_failure(&data, "--output-projector", json!({"action": "configure"}));
    assert!(
        err_after.contains("configure requires at least one output_projector setting"),
        "empty configure must still fail after prior UserOverride, got: {err_after}"
    );

    // 4. Configuring a single setting while an ephemeral env override is present must
    //    save and report ONLY the requested key and must NOT persist the env override.
    let out = Command::new(BIN)
        .args([
            "--output-projector",
            &json!({"action": "configure", "always_on_top": false}).to_string(),
        ])
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_OUTPUT_PROJECTOR_HIDE_CURSOR", "true")
        .output()
        .expect("run configure with env override");
    assert!(
        out.status.success(),
        "single-field configure failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let second: Value = serde_json::from_slice(&out.stdout).expect("configure JSON");
    assert_eq!(
        second["saved"],
        json!(["output_projector.always_on_top"]),
        "configure must report only the requested field: {second}"
    );
    assert_eq!(second["settings"], json!({"always_on_top": false}));

    // 5. Without the env var, hide_cursor remains false (never leaked into studio.json),
    //    while prior default_mode="windowed" and always_on_top=false remain persisted and
    //    continue seeding `open`.
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(
        status["settings"]["default_mode"]["value"],
        json!("windowed")
    );
    assert_eq!(status["settings"]["always_on_top"]["value"], json!(false));
    assert_eq!(status["settings"]["hide_cursor"]["value"], json!(false));
    assert_eq!(
        status["settings"]["hide_cursor"]["origin"],
        json!("BuiltInDefault")
    );

    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
    let (x, y) = window_origin(&targets);
    let opened = run_cli(
        &data,
        "--output-projector",
        json!({"action": "open", "source": "program", "x": x, "y": y, "width": 64, "height": 64}),
    );
    assert_eq!(opened["projector"]["mode"], json!("windowed"));
    assert_eq!(opened["projector"]["always_on_top"], json!(false));
}

#[test]
fn unrelated_cli_subcommands_never_mutate_output_projector_state() {
    let data = scratch_dir("unrelated-cli-nonmutation");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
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
            "save_on_exit": true
        }),
    );

    // Simulate persisted saved_layouts with empty active projectors and custom resized geometry.
    let state_path = data.join("output_projector.json");
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(&state_path).unwrap()).unwrap();
    doc["projectors"] = json!([]);
    doc["saved_layouts"][0]["x"] = json!(333);
    doc["saved_layouts"][0]["y"] = json!(222);
    doc["saved_layouts"][0]["width"] = json!(800);
    doc["saved_layouts"][0]["height"] = json!(450);
    let expected_bytes = serde_json::to_string_pretty(&doc).unwrap();
    fs::write(&state_path, &expected_bytes).unwrap();

    // Run unrelated CLI commands and read-only output_projector queries.
    let mem = run_cli(&data, "--memory-budget", json!({"action": "status"}));
    assert!(
        mem["mode"].is_string() && mem["system_ceiling"].is_u64(),
        "unexpected memory_budget status: {mem}"
    );
    let help = run_cli_args(&data, &["--help"]);
    assert!(help.status.success());
    let st = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(st["saved_layout_count"], json!(1));
    let _t = run_cli(&data, "--output-projector", json!({"action": "targets"}));

    // output_projector.json must remain byte-for-byte untouched.
    let after_bytes = fs::read_to_string(&state_path).unwrap();
    assert_eq!(
        after_bytes, expected_bytes,
        "unrelated CLI subcommands or read-only queries must never mutate output_projector.json"
    );
}

#[test]
fn operations_widget_preserves_output_projector_and_scene_collections_with_valid_digest() {
    use sha2::{Digest, Sha256};
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let doc: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let controls = doc["controls"].as_object().unwrap();
    assert!(
        controls.len() >= 48,
        "expected >= 48 merged controls (including output_projector, scene_collections, and whep_studio), got {}",
        controls.len()
    );
    for key in [
        "output_projector",
        "scene_collections",
        "recording_pause",
        "whep_studio",
        "layout_scaling",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
        "memory_budget",
    ] {
        assert!(
            controls.contains_key(key),
            "operations.dzv3 missing control {key}"
        );
    }
    let declared = doc["content_digest"].as_str().expect("content_digest");
    let mut body = doc.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 canonical content_digest mismatch"
    );
}

#[test]
fn render_frame_decodes_p6_ppm_with_whitespace_first_pixels_and_comments_and_rejects_corrupt_png() {
    let data = scratch_dir("ppm-whitespace-comments-e2e");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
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
            "badge": ""
        }),
    );

    // 1. P6 PPM whose first pixel is [32, 32, 32] (0x20 space bytes).
    let dark_ppm = data.join("dark_gray.ppm");
    let mut dark_bytes = b"P6\n4 4\n255\n".to_vec();
    for _ in 0..16 {
        dark_bytes.extend_from_slice(&[32, 32, 32]);
    }
    fs::write(&dark_ppm, dark_bytes).unwrap();
    let dark_out = data.join("dark_out.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": dark_ppm.to_string_lossy(),
            "output": dark_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let bmp = Bmp::parse(&fs::read(&dark_out).unwrap());
    assert_eq!(bmp.pixel(32, 32), [32, 32, 32]);

    // 2. P6 PPM with Netpbm `#` header comments and LF-leading pixel [10, 128, 200].
    let comment_ppm = data.join("comment_lf.ppm");
    let mut comment_bytes = b"P6\n# Created by Netpbm\n2 1\n255\n".to_vec();
    comment_bytes.extend_from_slice(&[10, 128, 200, 10, 128, 200]);
    fs::write(&comment_ppm, comment_bytes).unwrap();
    let comment_out = data.join("comment_out.bmp");
    run_cli(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": comment_ppm.to_string_lossy(),
            "output": comment_out.to_string_lossy(),
            "badge": ""
        }),
    );
    let cbmp = Bmp::parse(&fs::read(&comment_out).unwrap());
    assert_eq!(cbmp.pixel(16, 32), [10, 128, 200]);

    // 3. Corrupt `.png` fails cleanly with a PNG error (never falls through to PPM).
    let bad_png = data.join("corrupt.png");
    fs::write(&bad_png, b"corrupt-png-bytes").unwrap();
    let stderr = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": bad_png.to_string_lossy(),
            "output": data.join("should_not_exist.bmp").to_string_lossy(),
            "badge": ""
        }),
    );
    assert!(
        stderr.contains("PNG") && !stderr.contains("PPM"),
        "corrupt .png error should cite PNG rather than PPM fallback: {stderr}"
    );
}

#[test]
fn render_frame_rejects_source_path_traversal_regardless_of_file_existence() {
    let data = scratch_dir("source-path-traversal-ordering");
    let targets = run_cli(&data, "--output-projector", json!({"action": "targets"}));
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
            "width": 160,
            "height": 90
        }),
    );

    let out = data.join("never-written.png");

    // 1. Nonexistent `..` traversal reports traversal before file existence.
    let err_missing_parent = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": "../nonexistent-traversal.png",
            "output": out.to_string_lossy()
        }),
    );
    assert!(
        err_missing_parent.contains("must not contain '..'"),
        "nonexistent '..' source_path must be rejected for traversal first: {err_missing_parent}"
    );

    // 2. Nonexistent `.` traversal reports traversal before file existence.
    let err_missing_cur = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": "./nonexistent-traversal.png",
            "output": out.to_string_lossy()
        }),
    );
    assert!(
        err_missing_cur.contains("must not contain '.'"),
        "nonexistent '.' source_path must be rejected for traversal first: {err_missing_cur}"
    );

    // 3. Existing file reached via `..` traversal also reports traversal cleanly.
    let sub = data.join("sub");
    fs::create_dir_all(&sub).unwrap();
    let existing = write_ppm(&data, "existing.ppm", 16, 16, [120, 40, 200]);
    let via_parent = sub.join("..").join(existing.file_name().unwrap());
    let err_existing_parent = run_cli_failure(
        &data,
        "--output-projector",
        json!({
            "action": "render_frame",
            "projector": "projector-0",
            "source_path": via_parent.to_string_lossy(),
            "output": out.to_string_lossy()
        }),
    );
    assert!(
        err_existing_parent.contains("must not contain '..'"),
        "existing '..' source_path must be rejected for traversal: {err_existing_parent}"
    );

    // 4. Scoped failure left no output file and left projector-0 healthy.
    assert!(!out.exists(), "refused render_frame must not write output");
    let status = run_cli(&data, "--output-projector", json!({"action": "status"}));
    assert_eq!(status["active_count"], json!(1));
}
