//! End-to-end coverage for the broadcast multiview grid compositor.
//!
//! The tests drive the shipped module through its public interface: the
//! layout geometry is exact on every canvas, a rendered PNG or PPM decodes
//! back to real tally, scene, label and guide pixels, unsupported output
//! extensions are refused before any file is created, bad input and duplicate
//! CLI flags are refused with clear messages, saved settings and operation
//! defaults validate identically across CLI, MCP `settings_set`, and dotted
//! `settings.set`, and the same operation is driven through the command line
//! and the served MCP RPC surface.

use disc_library::multiview_grid::{self, TileRole};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh temporary folder removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join("disc-library-multiview-grid-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write a real binary P6 PPM picture filled with one colour.
fn write_ppm(path: &Path, width: u32, height: u32, rgb: [u8; 3]) {
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for _ in 0..(width as usize * height as usize) {
        bytes.extend_from_slice(&rgb);
    }
    fs::write(path, bytes).expect("the PPM picture is written");
}

/// One pixel of a decoded frame, as an RGB triple.
fn pixel(frame: &multiview_grid::Frame, x: u32, y: u32) -> [u8; 3] {
    let offset = (y as usize * frame.width as usize + x as usize) * 4;
    [frame.rgba[offset], frame.rgba[offset + 1], frame.rgba[offset + 2]]
}

/// The tile count one layout carries.
fn expected_count(name: &str) -> usize {
    match name {
        "2x2" => 4,
        "3x3" => 9,
        "4x4" => 16,
        "24_scenes" => 24,
        _ => 10,
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn seed_settings(data: &Path, overrides: Option<Value>) {
    // One line per value; index 9 is the MCP door, without which --serve
    // refuses to start.
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
    if let Some(overrides) = overrides {
        fs::write(
            data.join("studio.json"),
            json!({ "overrides": overrides }).to_string(),
        )
        .expect("the saved settings are written");
    }
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
        let port = listener.local_addr().expect("the port is reported").port();
        drop(listener);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "multiview-grid-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"].as_str().unwrap_or("").to_string()
    }

    fn rpc_fails(&self, method: &str, params: Value) -> String {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("expected JSON-RPC error for {method}: {value}"))
            .to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn layouts_tile_every_canvas_exactly() {
    assert_eq!(
        multiview_grid::LAYOUTS,
        [
            "2x2",
            "8_horizontal_top",
            "8_horizontal_bottom",
            "8_vertical_left",
            "3x3",
            "4x4",
            "24_scenes"
        ]
    );

    // The seven layouts tile the canvas exactly, at production sizes and at
    // sizes that do not divide evenly.
    for (width, height) in [(64u32, 64u32), (1920, 1080), (1001, 577), (3, 2)] {
        for name in multiview_grid::LAYOUTS {
            let tiles = multiview_grid::layout_tiles(name, width, height)
                .unwrap_or_else(|error| panic!("{name} tiles {width}x{height}: {error}"));
            assert_eq!(
                tiles.len(),
                expected_count(name),
                "{name} carries the wrong tile count"
            );
            let mut area = 0u64;
            for (position, tile) in tiles.iter().enumerate() {
                assert_eq!(tile.index, position, "{name} tile {position} lost its place");
                assert!(
                    tile.x + tile.width <= width,
                    "{name} tile {position} escapes the canvas"
                );
                assert!(
                    tile.y + tile.height <= height,
                    "{name} tile {position} escapes the canvas"
                );
                area += u64::from(tile.width) * u64::from(tile.height);
            }
            assert_eq!(
                area,
                u64::from(width) * u64::from(height),
                "{name} does not tile {width}x{height} exactly"
            );
        }
    }

    // The 2x2 grid at 64x64 is four 32x32 tiles.
    let tiles = multiview_grid::layout_tiles("2x2", 64, 64).expect("the 2x2 tiles");
    let corners = [(0, 0), (32, 0), (0, 32), (32, 32)];
    for (position, tile) in tiles.iter().enumerate() {
        assert_eq!((tile.x, tile.y), corners[position]);
        assert_eq!((tile.width, tile.height), (32, 32));
        assert_eq!(tile.role, TileRole::Scene);
    }

    // 8_horizontal_top carries preview and program on the top row and eight
    // scenes below.
    let tiles = multiview_grid::layout_tiles("8_horizontal_top", 640, 360).expect("the tiles");
    assert_eq!(tiles[0].role, TileRole::Preview);
    assert_eq!(
        (tiles[0].x, tiles[0].y, tiles[0].width, tiles[0].height),
        (0, 0, 320, 180)
    );
    assert_eq!(tiles[1].role, TileRole::Program);
    assert_eq!(
        (tiles[1].x, tiles[1].y, tiles[1].width, tiles[1].height),
        (320, 0, 320, 180)
    );
    for tile in &tiles[2..] {
        assert_eq!(tile.role, TileRole::Scene);
    }
    assert_eq!(
        (tiles[2].x, tiles[2].y, tiles[2].width, tiles[2].height),
        (0, 180, 160, 90)
    );
    assert_eq!(
        (tiles[5].x, tiles[5].y, tiles[5].width, tiles[5].height),
        (480, 180, 160, 90)
    );
    assert_eq!(
        (tiles[6].x, tiles[6].y, tiles[6].width, tiles[6].height),
        (0, 270, 160, 90)
    );
    assert_eq!(
        (tiles[9].x, tiles[9].y, tiles[9].width, tiles[9].height),
        (480, 270, 160, 90)
    );

    // 8_horizontal_bottom mirrors that arrangement.
    let tiles = multiview_grid::layout_tiles("8_horizontal_bottom", 640, 360)
        .expect("the tiles");
    for tile in &tiles[..8] {
        assert_eq!(tile.role, TileRole::Scene);
    }
    assert_eq!(tiles[8].role, TileRole::Preview);
    assert_eq!(
        (tiles[8].x, tiles[8].y, tiles[8].width, tiles[8].height),
        (0, 180, 320, 180)
    );
    assert_eq!(tiles[9].role, TileRole::Program);
    assert_eq!(
        (tiles[9].x, tiles[9].y, tiles[9].width, tiles[9].height),
        (320, 180, 320, 180)
    );

    // 8_vertical_left keeps preview and program in the left column.
    let tiles = multiview_grid::layout_tiles("8_vertical_left", 640, 360).expect("the tiles");
    assert_eq!(tiles[0].role, TileRole::Preview);
    assert_eq!(
        (tiles[0].x, tiles[0].y, tiles[0].width, tiles[0].height),
        (0, 0, 320, 180)
    );
    assert_eq!(tiles[1].role, TileRole::Program);
    assert_eq!(
        (tiles[1].x, tiles[1].y, tiles[1].width, tiles[1].height),
        (0, 180, 320, 180)
    );
    for tile in &tiles[2..] {
        assert_eq!(tile.role, TileRole::Scene);
        assert!(tile.x >= 320, "a scene tile left the right column");
    }

    // Bad input is refused.
    let error = multiview_grid::layout_tiles("5x5", 64, 64).expect_err("5x5 is not a layout");
    assert!(error.contains("Unknown layout '5x5'"), "{error}");
    let error = multiview_grid::layout_tiles("2x2", 0, 64).expect_err("a zero edge");
    assert!(error.contains("canvas width"), "{error}");

    // The layouts action reports the same geometry the compositor uses.
    let result = multiview_grid::operation(&json!({"action": "layouts", "width": 640, "height": 360}))
        .expect("the layouts action");
    assert_eq!(result["operation"], "multiview_grid");
    assert_eq!(result["action"], "layouts");
    assert_eq!(result["width"], 640);
    assert_eq!(result["height"], 360);
    let reported = result["layouts"].as_array().expect("the layout reports");
    assert_eq!(reported.len(), multiview_grid::LAYOUTS.len());
    for (position, report) in reported.iter().enumerate() {
        let name = report["name"].as_str().expect("the layout name");
        assert_eq!(name, multiview_grid::LAYOUTS[position]);
        assert!(
            !report["description"].as_str().unwrap_or("").is_empty(),
            "{name} carries no description"
        );
        let tiles = report["tiles"].as_array().expect("the layout tiles");
        let direct = multiview_grid::layout_tiles(name, 640, 360).expect("the direct tiles");
        assert_eq!(tiles.len(), direct.len(), "{name} reports the wrong tile count");
        assert_eq!(
            report["scene_tiles"],
            direct.iter().filter(|tile| tile.role == TileRole::Scene).count() as u64
        );
        for (index, (published, tile)) in tiles.iter().zip(direct.iter()).enumerate() {
            assert_eq!(published["index"], index as u64);
            assert_eq!(published["role"], tile.role.label());
            assert_eq!(published["x"], tile.x);
            assert_eq!(published["y"], tile.y);
            assert_eq!(published["width"], tile.width);
            assert_eq!(published["height"], tile.height);
        }
    }

    // The status action reports the defaults and the shipped tally colours.
    let status = multiview_grid::operation(&json!({"action": "status"})).expect("the status");
    assert_eq!(status["action"], "status");
    assert_eq!(status["layout"], multiview_grid::DEFAULT_LAYOUT);
    assert_eq!(status["width"], multiview_grid::DEFAULT_WIDTH as u64);
    assert_eq!(status["height"], multiview_grid::DEFAULT_HEIGHT as u64);
    assert_eq!(status["show_labels"], true);
    assert_eq!(status["show_safe_areas"], true);
    assert_eq!(status["tally_borders"], true);
    assert_eq!(status["layouts"], 7);
    assert_eq!(status["tally"]["program"], "#E53935");
    assert_eq!(status["tally"]["preview"], "#43A047");
    assert_eq!(status["tally"]["inactive"], "#37474F");
    assert_eq!(status["guides"]["action_safe"], "90%");
    assert_eq!(status["guides"]["title_safe"], "80%");
    assert_eq!(status["guides"]["center_cut"], "4:3");

    // All six settings fields are accepted by every action, because the
    // settings layer injects them into every call.
    let status = multiview_grid::operation(&json!({
        "action": "status",
        "layout": "2x2",
        "show_labels": false,
        "show_safe_areas": false,
        "tally_borders": false,
        "width": 64,
        "height": 64,
    }))
    .expect("the settings fields are accepted");
    assert_eq!(status["layout"], "2x2");
    assert_eq!(status["width"], 64);
    assert_eq!(status["height"], 64);
    assert_eq!(status["show_labels"], false);
    assert_eq!(status["show_safe_areas"], false);
    assert_eq!(status["tally_borders"], false);
    assert_eq!(status["scene_tiles"], 4);
}

#[test]
fn render_writes_a_real_png_with_borders_scenes_labels_and_guides() {
    let scratch = Scratch::new("render");
    let dir = scratch.path();
    let camera = dir.join("camera.ppm");
    write_ppm(&camera, 16, 8, [255, 0, 0]);

    let mut input = json!({
        "action": "render",
        "layout": "8_horizontal_top",
        "width": 640,
        "height": 360,
        "border_width": 4,
        "show_labels": false,
        "show_safe_areas": false,
        "tally_borders": true,
        "scenes": [
            {"source": camera.display().to_string(), "tile": 2},
            {"color": "#00FF00", "tile": 3},
            {"pattern": "bars", "tile": 4},
        ],
    });
    let plain = dir.join("plain.png");
    input["output"] = json!(plain.display().to_string());
    let result = multiview_grid::operation(&input).expect("the render");
    assert_eq!(result["operation"], "multiview_grid");
    assert_eq!(result["action"], "render");
    assert_eq!(result["width"], 640);
    assert_eq!(result["height"], 360);
    assert_eq!(result["border_width"], 4);
    assert_eq!(result["show_labels"], false);
    assert_eq!(result["show_safe_areas"], false);
    assert_eq!(result["tally_borders"], true);
    assert_eq!(result["scenes"], 3);
    assert_eq!(result["scene_tiles"], 8);
    assert_eq!(result["bytes"], fs::metadata(&plain).expect("the file size").len());
    assert!(Path::new(result["output"].as_str().expect("the output path")).is_file());
    let tiles = result["tiles"].as_array().expect("the tile metadata");
    assert_eq!(tiles[0]["label"], Value::Null);
    assert_eq!(tiles[0]["empty"], true);
    assert_eq!(tiles[2]["source"], camera.display().to_string());
    assert_eq!(tiles[2]["empty"], false);
    assert_eq!(tiles[3]["source"], "#00FF00");
    assert_eq!(tiles[4]["source"], "bars:640x360");
    assert_eq!(tiles[9]["empty"], true);

    // The written file is a genuine PNG that decodes back to the exact
    // composited pixels.
    let bytes = fs::read(&plain).expect("the PNG is read");
    assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let frame = multiview_grid::decode_png_file(&plain).expect("the rendered PNG decodes");
    assert_eq!((frame.width, frame.height), (640, 360));
    // The program tile carries the red tally border and an empty interior.
    assert_eq!(pixel(&frame, 321, 1), multiview_grid::PROGRAM_BORDER);
    assert_eq!(pixel(&frame, 400, 100), multiview_grid::EMPTY_TILE);
    // The preview tile carries the green border.
    assert_eq!(pixel(&frame, 1, 1), multiview_grid::PREVIEW_BORDER);
    // The empty scene tile carries the slate border.
    assert_eq!(pixel(&frame, 481, 271), multiview_grid::INACTIVE_BORDER);
    assert_eq!(pixel(&frame, 560, 315), multiview_grid::EMPTY_TILE);
    // The red PPM scene fills its tile centred: 16x8 scales to 160x80 at
    // (0, 185) inside the 160x90 tile.
    assert_eq!(pixel(&frame, 80, 220), [255, 0, 0]);
    assert_eq!(pixel(&frame, 80, 260), [255, 0, 0]);
    // The green colour scene fills its tile completely.
    assert_eq!(pixel(&frame, 240, 220), [0, 255, 0]);
    // The bars pattern's first bar column is white.
    assert_eq!(pixel(&frame, 330, 225), [255, 255, 255]);

    // With labels on, the bitmap font draws white glyphs over the dark pill
    // at the bottom left of every tile.
    let mut labelled = input.clone();
    labelled["show_labels"] = json!(true);
    let with_labels = dir.join("labelled.png");
    labelled["output"] = json!(with_labels.display().to_string());
    let result = multiview_grid::operation(&labelled).expect("the labelled render");
    assert_eq!(result["show_labels"], true);
    let tiles = result["tiles"].as_array().expect("the tile metadata");
    assert_eq!(tiles[0]["label"], "PREVIEW");
    assert_eq!(tiles[1]["label"], "PROGRAM");
    assert_eq!(tiles[2]["label"], "Scene 1");
    assert_eq!(tiles[9]["label"], "EMPTY");
    let frame = multiview_grid::decode_png_file(&with_labels).expect("the labelled PNG decodes");
    // The label pill of tile 2 spans x 6..100 and y 236..264: dark pill
    // pixels over the red scene and white glyph pixels.
    let mut white = 0usize;
    let mut pill = 0usize;
    for y in 236u32..264 {
        for x in 6u32..120 {
            match pixel(&frame, x, y) {
                [255, 255, 255] => white += 1,
                [77, 0, 0] => pill += 1,
                _ => {}
            }
        }
    }
    assert!(white > 0, "the bitmap font drew no white glyph pixels");
    assert!(pill > 0, "the label pill drew no dark pixels");
    // The unlabelled render carries neither in the same region.
    let frame = multiview_grid::decode_png_file(&plain).expect("the plain PNG decodes");
    let mut white = 0usize;
    let mut pill = 0usize;
    for y in 236u32..264 {
        for x in 6u32..120 {
            match pixel(&frame, x, y) {
                [255, 255, 255] => white += 1,
                [77, 0, 0] => pill += 1,
                _ => {}
            }
        }
    }
    assert_eq!(white, 0, "the plain render drew glyph pixels");
    assert_eq!(pill, 0, "the plain render drew pill pixels");

    // With the safe-area guides on, the program and preview tiles carry the
    // magenta guides and the scene tiles carry none.
    let mut guided = input.clone();
    guided["show_safe_areas"] = json!(true);
    guided["guide_color"] = json!("#FF00FF");
    guided["guide_opacity"] = json!(1.0);
    let with_guides = dir.join("guided.png");
    guided["output"] = json!(with_guides.display().to_string());
    let result = multiview_grid::operation(&guided).expect("the guided render");
    assert_eq!(result["show_safe_areas"], true);
    let frame = multiview_grid::decode_png_file(&with_guides).expect("the guided PNG decodes");
    let magenta = [255, 0, 255];
    // The program tile at (320, 0, 320, 180): the action-safe corner sits at
    // (336, 9), the title-safe corner at (352, 18) and the 4:3 centre-cut
    // guides at x 360..362 and 598..600.
    assert_eq!(pixel(&frame, 336, 9), magenta);
    assert_eq!(pixel(&frame, 352, 18), magenta);
    assert_eq!(pixel(&frame, 400, 170), magenta);
    assert_eq!(pixel(&frame, 361, 90), magenta);
    assert_eq!(pixel(&frame, 599, 90), magenta);
    // A pixel between the border and the action box stays the empty tile.
    assert_eq!(pixel(&frame, 330, 90), multiview_grid::EMPTY_TILE);
    // The scene tile carries no guides: (16, 189) is the red scene.
    assert_eq!(pixel(&frame, 16, 189), [255, 0, 0]);
}

#[test]
fn safe_areas_overlays_guides_on_a_real_frame() {
    let scratch = Scratch::new("safe-areas");
    let dir = scratch.path();
    let source = dir.join("source.ppm");
    write_ppm(&source, 160, 120, [0, 0, 0]);
    let overlay = dir.join("overlay.png");
    let result = multiview_grid::operation(&json!({
        "action": "safe_areas",
        "source": source.display().to_string(),
        "output": overlay.display().to_string(),
        "guide_color": "#FF00FF",
        "guide_opacity": 1.0,
    }))
    .expect("the safe areas overlay");
    assert_eq!(result["operation"], "multiview_grid");
    assert_eq!(result["action"], "safe_areas");
    assert_eq!(result["width"], 160);
    assert_eq!(result["height"], 120);
    assert_eq!(result["source"], source.display().to_string());
    assert_eq!(result["guide_color"], "#FF00FF");
    assert_eq!(result["guide_opacity"], 1.0);
    assert_eq!(result["bytes"], fs::metadata(&overlay).expect("the file size").len());
    let guides = &result["guides"];
    assert_eq!(
        guides["action_safe"],
        json!({"x": 8, "y": 6, "width": 144, "height": 108})
    );
    assert_eq!(
        guides["title_safe"],
        json!({"x": 16, "y": 12, "width": 128, "height": 96})
    );
    assert_eq!(
        guides["center_cut"],
        json!({"left": 0, "right": 160, "width": 160})
    );

    let frame = multiview_grid::decode_png_file(&overlay).expect("the overlay decodes");
    assert_eq!((frame.width, frame.height), (160, 120));
    let magenta = [255, 0, 255];
    // The action-safe and title-safe outlines, the 4:3 centre-cut guides and
    // the untouched source in between.
    assert_eq!(pixel(&frame, 8, 6), magenta);
    assert_eq!(pixel(&frame, 16, 12), magenta);
    assert_eq!(pixel(&frame, 40, 113), magenta);
    assert_eq!(pixel(&frame, 40, 107), magenta);
    assert_eq!(pixel(&frame, 0, 60), magenta);
    assert_eq!(pixel(&frame, 159, 60), magenta);
    assert_eq!(pixel(&frame, 40, 60), [0, 0, 0]);
    assert_eq!(pixel(&frame, 5, 5), [0, 0, 0]);

    // A missing source is refused with a clear message.
    let error = multiview_grid::operation(&json!({
        "action": "safe_areas",
        "source": dir.join("missing.ppm").display().to_string(),
        "output": overlay.display().to_string(),
    }))
    .expect_err("the missing source fails");
    assert!(error.contains("Scene file not found"), "{error}");
}

#[test]
fn operation_refuses_bad_input_with_clear_errors() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"action": "bogus"}), "Unknown action 'bogus'"),
        (json!({}), "Missing action"),
        (json!("text"), "must be a JSON object"),
        (json!([]), "must be a JSON object"),
        (json!({"action": "status", "bogus": 1}), "Unknown field 'bogus'"),
        (json!({"action": "status", "layout": "5x5"}), "Unknown layout '5x5'"),
        (json!({"action": "status", "width": 0}), "canvas width must be between 1 and 16384"),
        (json!({"action": "status", "height": 20000}), "canvas height must be between 1 and 16384"),
        (json!({"action": "status", "width": "wide"}), "Field 'width' must be a number"),
        (json!({"action": "layouts", "width": 1.5}), "Field 'width' must be a whole number"),
        (json!({"action": "status", "show_labels": "yes"}), "Field 'show_labels' must be true or false"),
        (json!({"action": "render", "output": "/tmp/x.png"}), "needs a scenes array"),
        (json!({"action": "render", "scenes": [], "output": "/tmp/x.png"}), "at least one scene"),
        (json!({"action": "render", "scenes": [{"color": "#FF0000"}]}), "needs an output path"),
        (
            json!({"action": "render", "scenes": [{"color": "#FF0000", "pattern": "bars"}], "output": "/tmp/x.png"}),
            "exactly one of source, color or pattern",
        ),
        (
            json!({"action": "render", "scenes": [{"color": "#FF0000", "tile": 99}], "output": "/tmp/x.png"}),
            "out of range",
        ),
        (
            json!({"action": "render", "scenes": [{"color": "#FF0000", "tile": 1}, {"color": "#00FF00", "tile": 1}], "output": "/tmp/x.png"}),
            "assigned twice",
        ),
        (
            json!({"action": "render", "scenes": [{"color": "#FF0000", "label": 4}], "output": "/tmp/x.png"}),
            "label must be a string",
        ),
        (
            json!({"action": "render", "scenes": [{"color": "GG0000"}], "output": "/tmp/x.png"}),
            "#RRGGBB",
        ),
        (
            json!({"action": "render", "scenes": [{"source": "/nonexistent/camera.ppm"}], "output": "/tmp/x.png"}),
            "Scene file not found",
        ),
        (
            json!({"action": "render", "scenes": [{"color": "#FF0000"}], "output": "/tmp/x.png", "border_width": 0}),
            "border_width' must be between 1 and 64",
        ),
        (
            json!({"action": "render", "scenes": [{"source": "/nonexistent/camera.ppm", "width": 8}], "output": "/tmp/x.png"}),
            "width and height must be given together",
        ),
        (
            json!({
                "action": "safe_areas",
                "source": "/x",
                "output": "/tmp/y.png",
                "guide_opacity": 1.5
            }),
            "between zero and one",
        ),
        (
            json!({
                "action": "safe_areas",
                "source": "/x",
                "output": "/tmp/y.png",
                "guide_color": "FF00FF"
            }),
            "#RRGGBB",
        ),
        (json!({"action": "safe_areas", "output": "/tmp/y.png"}), "needs a source image path"),
        (
            json!({"action": "safe_areas", "scenes": [], "source": "/x", "output": "/tmp/y.png"}),
            "Unknown field 'scenes'",
        ),
    ];
    for (input, expected) in cases {
        let error = multiview_grid::operation(&input)
            .err()
            .unwrap_or_else(|| panic!("{input} unexpectedly succeeded"));
        assert!(
            error.contains(expected),
            "{input} gave {error:?}, expected {expected:?}"
        );
    }
}

#[test]
fn cli_drives_every_multiview_action() {
    let scratch = Scratch::new("cli");
    let data = scratch.data();

    // The status action reports the shipped defaults.
    let status = cli_ok(&data, &["--multiview-grid", "status"]);
    assert_eq!(status["operation"], "multiview_grid");
    assert_eq!(status["action"], "status");
    assert_eq!(status["layout"], "8_horizontal_top");
    assert_eq!(status["width"], 1920);
    assert_eq!(status["height"], 1080);
    assert_eq!(status["layouts"], 7);
    assert_eq!(status["tally"]["program"], "#E53935");
    assert_eq!(status["tally"]["preview"], "#43A047");
    assert_eq!(status["tally"]["inactive"], "#37474F");

    // Saved settings reach every action through the prefix injection.
    cli_ok(&data, &["--settings-set", "multiview.layout=2x2"]);
    cli_ok(&data, &["--settings-set", "multiview.width=640"]);
    cli_ok(&data, &["--settings-set", "multiview.height=360"]);
    cli_ok(&data, &["--settings-set", "multiview.show_labels=false"]);
    cli_ok(&data, &["--settings-set", "multiview.tally_borders=false"]);
    let status = cli_ok(&data, &["--multiview-grid", "status"]);
    assert_eq!(status["layout"], "2x2");
    assert_eq!(status["width"], 640);
    assert_eq!(status["height"], 360);
    assert_eq!(status["show_labels"], false);
    assert_eq!(status["tally_borders"], false);

    // The layouts action tiles the saved canvas exactly.
    let layouts = cli_ok(&data, &["--multiview-grid", "layouts"]);
    let reported = layouts["layouts"].as_array().expect("the layout reports");
    let grid = reported
        .iter()
        .find(|report| report["name"] == "2x2")
        .expect("the 2x2 layout");
    let tiles = grid["tiles"].as_array().expect("the 2x2 tiles");
    assert_eq!(tiles.len(), 4);
    let corners = [(0u64, 0u64), (320, 0), (0, 180), (320, 180)];
    for (position, tile) in tiles.iter().enumerate() {
        assert_eq!(tile["x"].as_u64(), Some(corners[position].0));
        assert_eq!(tile["y"].as_u64(), Some(corners[position].1));
        assert_eq!(tile["width"].as_u64(), Some(320));
        assert_eq!(tile["height"].as_u64(), Some(180));
    }

    // The action-then-body argument form works as well.
    let layouts = cli_ok(&data, &["--multiview-grid", "layouts", r#"{"width":64,"height":64}"#]);
    assert_eq!(layouts["width"], 64);
    assert_eq!(layouts["height"], 64);

    // The render action writes a real PNG that decodes back to the scene.
    let camera = scratch.path().join("camera.ppm");
    write_ppm(&camera, 16, 8, [255, 0, 0]);
    let out = scratch.path().join("cli-multiview.png");
    let render = cli_ok(
        &data,
        &[
            "--multiview-grid",
            "render",
            &format!(
                r#"{{"scenes":[{{"source":"{}"}}],"output":"{}"}}"#,
                camera.display(),
                out.display()
            ),
        ],
    );
    assert_eq!(render["layout"], "2x2");
    assert_eq!(render["width"], 640);
    assert_eq!(render["height"], 360);
    assert_eq!(render["scenes"], 1);
    assert_eq!(render["tally_borders"], false);
    assert_eq!(render["show_labels"], false);
    assert_eq!(render["bytes"], fs::metadata(&out).expect("the file size").len());
    let frame = multiview_grid::decode_png_file(&out).expect("the rendered PNG decodes");
    // The 16x8 camera picture fills the 320x180 tile at 20x, centred
    // vertically at y 10..170; the saved settings keep the tile plain.
    assert_eq!(pixel(&frame, 160, 90), [255, 0, 0]);
    assert_eq!(pixel(&frame, 160, 5), multiview_grid::EMPTY_TILE);

    // The safe_areas action overlays the guides on a real frame.
    let source = scratch.path().join("source.ppm");
    write_ppm(&source, 160, 120, [10, 20, 30]);
    let overlay = scratch.path().join("cli-overlay.png");
    let safe = cli_ok(
        &data,
        &[
            "--multiview-grid",
            "safe_areas",
            &format!(
                r##"{{"source":"{}","output":"{}","guide_color":"#FF00FF","guide_opacity":1.0}}"##,
                source.display(),
                overlay.display()
            ),
        ],
    );
    assert_eq!(safe["action"], "safe_areas");
    assert_eq!(safe["guides"]["action_safe"]["x"], 8);
    assert_eq!(safe["guides"]["title_safe"]["x"], 16);
    let frame = multiview_grid::decode_png_file(&overlay).expect("the overlay decodes");
    assert_eq!(pixel(&frame, 8, 6), [255, 0, 255]);
    assert_eq!(pixel(&frame, 40, 60), [10, 20, 30]);

    // Error paths exit non-zero with the module's message.
    let error = cli_fails(&data, &["--multiview-grid", "bogus"]);
    assert!(error.contains("Unknown action 'bogus'"), "{error}");
    let error = cli_fails(&data, &["--multiview-grid", "render", "{}"]);
    assert!(error.contains("needs an output path"), "{error}");
    let error = cli_fails(&data, &["--multiview-grid", "render", r#"{"output":"/tmp/x.png"}"#]);
    assert!(error.contains("needs a scenes array"), "{error}");
    let error = cli_fails(&data, &["--settings-set", "multiview.layout=9x9"]);
    assert!(error.contains("use one of"), "{error}");
}

#[test]
fn served_rpc_lists_and_calls_the_multiview_tool() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    seed_settings(
        &data,
        Some(json!({
            "multiview.layout": "2x2",
            "multiview.width": 640,
            "multiview.height": 360,
        })),
    );
    let server = Server::start(&data);
    let catalog = server.handshake();

    // The tool is served with the action enum and the typed properties the
    // operations widget declares.
    let tools = catalog["tools"].as_array().expect("the catalog lists tools");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("multiview_grid"))
        .expect("the catalog exposes multiview_grid")
        .clone();
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("multiview")),
        "the tool carries no description"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "multiview_grid MCP schema must forbid additionalProperties: {tool}"
    );
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(
        properties["action"]["enum"],
        json!(["status", "layouts", "render", "safe_areas"])
    );
    assert_eq!(
        properties["layout"]["enum"],
        json!([
            "2x2",
            "8_horizontal_top",
            "8_horizontal_bottom",
            "8_vertical_left",
            "3x3",
            "4x4",
            "24_scenes"
        ])
    );
    assert_eq!(properties["show_labels"]["type"], "boolean");
    assert_eq!(properties["show_safe_areas"]["type"], "boolean");
    assert_eq!(properties["tally_borders"]["type"], "boolean");
    assert_eq!(properties["width"], json!({"type": "integer", "minimum": 1, "maximum": 16384}));
    assert_eq!(properties["height"], json!({"type": "integer", "minimum": 1, "maximum": 16384}));
    assert_eq!(properties["border_width"], json!({"type": "integer", "minimum": 1, "maximum": 64}));
    assert_eq!(properties["guide_opacity"], json!({"type": "number", "minimum": 0.0, "maximum": 1.0}));
    assert_eq!(properties["guide_color"]["type"], "string");
    assert_eq!(properties["source"]["type"], "string");
    assert_eq!(properties["source"]["pattern"], "\\S");
    assert_eq!(properties["output"]["type"], "string");
    assert_eq!(properties["output"]["pattern"], "\\S");
    assert_eq!(properties["overwrite"], json!({"type": "boolean"}));
    assert!(
        tool["inputSchema"]["oneOf"].is_array(),
        "multiview_grid MCP schema must declare oneOf for direct action vs input wrapper"
    );
    assert_eq!(properties["scenes"]["type"], "array");
    assert_eq!(properties["scenes"]["minItems"], json!(1));
    assert_eq!(properties["scenes"]["items"]["additionalProperties"], json!(false));
    assert!(
        properties["scenes"]["items"]["oneOf"].is_array(),
        "multiview_grid scenes items must declare oneOf requiring exactly one of source, color or pattern"
    );
    assert_eq!(properties["input"]["type"], json!(["object", "string"]));

    // The status call answers through the served surface, carrying the saved
    // overrides through the prefix injection.
    let status = server.call("multiview_grid", json!({"action": "status"}));
    assert_eq!(status["operation"], "multiview_grid");
    assert_eq!(status["action"], "status");
    assert_eq!(status["layout"], "2x2");
    assert_eq!(status["width"], 640);
    assert_eq!(status["height"], 360);

    // Exercise the studio client against the current server key and registry.
    let connection = data.join("connection");
    fs::write(&connection, format!("127.0.0.1:{}\n{}\n", server.port, server.key)).unwrap();
    let studio = cli_ok(&data, &[
        "--studio", connection.to_str().unwrap(), "multiview_grid", r#"{"action":"status"}"#,
    ]);
    assert_eq!(studio, status);

    // The render call writes a real PNG on the server's file system.
    let camera = scratch.path().join("camera.ppm");
    write_ppm(&camera, 16, 8, [0, 0, 255]);
    let out = scratch.path().join("served.png");
    let render = server.call(
        "multiview_grid",
        json!({
            "action": "render",
            "scenes": [{"source": camera.display().to_string()}],
            "output": out.display().to_string(),
        }),
    );
    assert_eq!(render["layout"], "2x2");
    assert_eq!(render["width"], 640);
    assert_eq!(render["scenes"], 1);
    assert_eq!(render["format"], "png");
    let frame = multiview_grid::decode_png_file(&out).expect("the served PNG decodes");
    // The 2x2 grid at 640x360: the blue camera picture fills tile 0 at 20x,
    // centred vertically at y 10..170.
    assert_eq!(pixel(&frame, 160, 90), [0, 0, 255]);

    // Invalid direct and wrapped actions, unknown fields, mixed input, and null/blank values fail.
    let error = server.fails("multiview_grid", json!({"action": "bogus"}));
    assert!(error.contains("Invalid action") || error.contains("Unknown action"), "{error}");
    let error = server.fails("multiview_grid", json!({"input": {"action": "bogus"}}));
    assert!(error.contains("Unknown action 'bogus'"), "{error}");
    let error = server.fails("multiview_grid", json!({"action": "status", "unknown_prop": 1}));
    assert!(
        error.contains("Unknown multiview_grid field 'unknown_prop'"),
        "{error}"
    );
    let error = server.fails(
        "multiview_grid",
        json!({"input": {"action": "status"}, "layout": "2x2"}),
    );
    assert!(error.contains("Use either input or direct operation arguments"), "{error}");
}

#[test]
fn environment_edges_and_resource_modes_are_scoped_to_the_requested_operation() {
    let scratch = Scratch::new("policy");
    let data = scratch.data();
    seed_settings(&data, None);
    for axis in ["WIDTH", "HEIGHT"] {
        let variable = format!("DISC_LIBRARY_MULTIVIEW_{axis}");
        let status = |edge: &str| {
            command(&data, &["--multiview-grid", "status"])
                .env(&variable, edge)
                .output()
                .unwrap()
        };
        let bad = status("20000");
        assert!(!bad.status.success());
        assert!(combined(&bad).contains(&variable), "{}", combined(&bad));
        let good = status("16384");
        assert!(good.status.success(), "{}", combined(&good));
        let parsed: Value = serde_json::from_slice(&good.stdout).unwrap();
        assert_eq!(parsed[axis.to_ascii_lowercase()], 16384);
    }

    let source = scratch.path().join("camera.ppm");
    write_ppm(&source, 256, 256, [12, 34, 56]);
    let output = scratch.path().join("safe.png");
    let request = json!({"action":"safe_areas", "source":source, "output":output}).to_string();
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=500000"]);
    for mode in ["standard", "performance"] {
        cli_ok(&data, &["--settings-set", &format!("memory_budget.mode={mode}")]);
        let error = cli_fails(&data, &["--multiview-grid", &request]);
        assert!(error.contains("PNG encoding"), "{error}");
        assert!(!output.exists());
    }
    let result = cli_ok(&data, &["--yolo", "--multiview-grid", &request]);
    assert_eq!(result["bytes"], output.metadata().unwrap().len());
    let decoded = multiview_grid::decode_png_file(&output).unwrap();
    assert_eq!(pixel(&decoded, 128, 128), [12, 34, 56]);
}

#[test]
fn output_format_spoofing_is_refused_on_cli_and_mcp_with_zero_files_created() {
    let scratch = Scratch::new("output-spoof");
    let data = scratch.data();
    seed_settings(&data, None);
    let out_dir = scratch.path().join("out");
    fs::create_dir_all(&out_dir).expect("the output dir is created");
    let camera = scratch.path().join("camera.ppm");
    write_ppm(&camera, 32, 16, [0x40, 0x80, 0xC0]);

    let server = Server::start(&data);
    let _ = server.handshake();

    let bad_names = [
        "spoof.mp4",
        "spoof.jpg",
        "spoof.bmp",
        "spoof.xyz",
        "missing_ext",
        "trailing_dot.",
    ];

    for bad_name in bad_names {
        let cli_render_out = out_dir.join(format!("cli-render-{bad_name}"));
        let err = cli_fails(
            &data,
            &[
                "--multiview-grid",
                "render",
                &json!({
                    "layout": "2x2",
                    "width": 64,
                    "height": 32,
                    "scenes": [{"source": camera.display().to_string()}],
                    "output": cli_render_out.display().to_string(),
                })
                .to_string(),
            ],
        );
        assert!(err.contains("Unsupported output format"), "CLI render {bad_name}: {err}");
        assert!(!cli_render_out.exists(), "CLI render created file for {bad_name}");

        let cli_safe_out = out_dir.join(format!("cli-safe-{bad_name}"));
        let err = cli_fails(
            &data,
            &[
                "--multiview-grid",
                "safe_areas",
                &json!({
                    "source": camera.display().to_string(),
                    "output": cli_safe_out.display().to_string(),
                })
                .to_string(),
            ],
        );
        assert!(err.contains("Unsupported output format"), "CLI safe_areas {bad_name}: {err}");
        assert!(!cli_safe_out.exists(), "CLI safe_areas created file for {bad_name}");

        let mcp_render_out = out_dir.join(format!("mcp-render-{bad_name}"));
        let err = server.fails(
            "multiview_grid",
            json!({
                "action": "render",
                "layout": "2x2",
                "width": 64,
                "height": 32,
                "scenes": [{"source": camera.display().to_string()}],
                "output": mcp_render_out.display().to_string(),
            }),
        );
        assert!(err.contains("Unsupported output format"), "MCP render {bad_name}: {err}");
        assert!(!mcp_render_out.exists(), "MCP render created file for {bad_name}");

        let mcp_safe_out = out_dir.join(format!("mcp-safe-{bad_name}"));
        let err = server.fails(
            "multiview_grid",
            json!({
                "action": "safe_areas",
                "source": camera.display().to_string(),
                "output": mcp_safe_out.display().to_string(),
            }),
        );
        assert!(err.contains("Unsupported output format"), "MCP safe_areas {bad_name}: {err}");
        assert!(!mcp_safe_out.exists(), "MCP safe_areas created file for {bad_name}");
    }

    // Zero files were created inside out_dir across all 24 spoof attempts.
    assert_eq!(
        fs::read_dir(&out_dir).expect("read out_dir").count(),
        0,
        "refused spoof outputs must leave zero files behind"
    );

    // Genuine .ppm output writes real P6 PPM bytes (not PNG) on both CLI and MCP.
    let cli_ppm = out_dir.join("cli-grid.ppm");
    let res = cli_ok(
        &data,
        &[
            "--multiview-grid",
            "render",
            &json!({
                "layout": "2x2",
                "width": 64,
                "height": 32,
                "scenes": [{"color": "#224466"}],
                "output": cli_ppm.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "ppm");
    let raw = fs::read(&cli_ppm).expect("cli-grid.ppm exists");
    assert!(raw.starts_with(b"P6\n64 32\n255\n"));

    let mcp_ppm = out_dir.join("mcp-safe.ppm");
    let res = server.call(
        "multiview_grid",
        json!({
            "action": "safe_areas",
            "source": camera.display().to_string(),
            "output": mcp_ppm.display().to_string(),
        }),
    );
    assert_eq!(res["format"], "ppm");
    let raw = fs::read(&mcp_ppm).expect("mcp-safe.ppm exists");
    assert!(raw.starts_with(b"P6\n32 16\n255\n"));
}

#[test]
fn strict_validation_duplicate_cli_flags_and_settings_parity_across_cli_mcp_and_dotted_rpc() {
    let scratch = Scratch::new("parity");
    let data = scratch.data();
    seed_settings(&data, None);
    let server = Server::start(&data);
    let _ = server.handshake();

    let studio_path = data.join("studio.json");
    let snapshot_studio = || fs::read_to_string(&studio_path).ok();

    // 1. Duplicate CLI flags and extra arguments are refused.
    for dup_args in [
        vec!["--multiview-grid", "status", "--multiview-grid", "status"],
        vec!["--multiview-grid", "--multiview-grid", "status"],
        vec!["--multiview-grid", "status", r#"{"action":"layouts"}"#],
        vec!["--multiview-grid", r#"{"action":"status"}"#, "--extra"],
        vec!["--settings-set", "multiview.layout=2x2", "--settings-set", "multiview.layout=3x3"],
    ] {
        let err = cli_fails(&data, &dup_args);
        assert!(!err.trim().is_empty(), "{dup_args:?} failed without message");
    }

    // The action named in the positional argument and again in the body names
    // one action, so the command answers with it.
    let agreed = cli_ok(&data, &["--multiview-grid", "status", r#"{"action":"status"}"#]);
    assert_eq!(agreed["action"], "status");
    assert_eq!(agreed["operation"], "multiview_grid");

    // 2. Null, blank, and cross-action unknown fields are refused on CLI and MCP.
    let bad_payloads = [
        json!({"action": null}),
        json!({"action": ""}),
        json!({"action": "   "}),
        json!({"action": "status", "layout": null}),
        json!({"action": "status", "layout": ""}),
        json!({"action": "status", "width": null}),
        json!({"action": "status", "show_labels": null}),
        json!({"action": "status", "bogus": 1}),
        json!({"action": "layouts", "layout": "2x2"}),
        json!({"action": "safe_areas", "source": " ", "output": "/tmp/a.png"}),
        json!({"action": "safe_areas", "source": "/x.ppm", "output": " "}),
        json!({"action": "safe_areas", "source": "/x.ppm", "output": "/tmp/a.png", "layout": "2x2"}),
        json!({"action": "safe_areas", "source": "/x.ppm", "output": "/tmp/a.png", "guide_color": null}),
        json!({"action": "safe_areas", "source": "/x.ppm", "output": "/tmp/a.png", "guide_opacity": null}),
        json!({"action": "render", "scenes": [{"color": "#FF0000", "label": null}], "output": "/tmp/a.png"}),
        json!({"action": "render", "scenes": [{"color": "#FF0000", "label": "   "}], "output": "/tmp/a.png"}),
        json!({"action": "render", "scenes": [{"color": "#FF0000", "source": null}], "output": "/tmp/a.png"}),
        json!({"action": "render", "scenes": [{"color": "#FF0000"}], "output": "/tmp/a.png", "border_width": null}),
    ];
    for payload in &bad_payloads {
        let _ = cli_fails(&data, &["--multiview-grid", &payload.to_string()]);
        let _ = server.fails("multiview_grid", payload.clone());
        let _ = server.fails("multiview_grid", json!({"input": payload}));
    }

    // 3. Invalid multiview_grid operation_defaults are refused identically on
    //    CLI --settings-set, MCP settings_set, and dotted settings.set with zero
    //    mutation of studio.json.
    let before = snapshot_studio();
    let bad_defaults = [
        "not-json",
        "[]",
        r#"{"bogus":1}"#,
        r#"{"action":"status"}"#,
        r#"{"scenes":[]}"#,
        r#"{"output":"/tmp/x.png"}"#,
        r#"{"source":"/tmp/x.ppm"}"#,
        r#"{"layout":"5x5"}"#,
        r#"{"layout":null}"#,
        r#"{"layout":""}"#,
        r#"{"width":0}"#,
        r#"{"width":20000}"#,
        r#"{"width":null}"#,
        r#"{"border_width":0}"#,
        r#"{"border_width":65}"#,
        r#"{"guide_color":"not-hex"}"#,
        r#"{"guide_opacity":1.5}"#,
        r#"{"show_labels":"yes"}"#,
    ];
    for bad in bad_defaults {
        let _ = cli_fails(&data, &["--settings-set", &format!("multiview_grid={bad}")]);
        assert_eq!(snapshot_studio(), before, "CLI mutated studio.json on bad multiview_grid={bad}");

        let _ = server.fails("settings_set", json!({"key": "multiview_grid", "value": bad}));
        assert_eq!(snapshot_studio(), before, "MCP settings_set mutated studio.json on bad multiview_grid={bad}");

        let _ = server.rpc_fails("settings.set", json!({"key": "multiview_grid", "value": bad}));
        assert_eq!(snapshot_studio(), before, "dotted settings.set mutated studio.json on bad multiview_grid={bad}");
    }

    // Invalid multiview.width/height/layout settings are refused identically across all three paths.
    for (key, bad_cli, bad_json) in [
        ("multiview.width", "0", json!(0)),
        ("multiview.width", "20000", json!(20000)),
        ("multiview.height", "20000", json!(20000)),
        ("multiview.layout", "9x9", json!("9x9")),
    ] {
        let _ = cli_fails(&data, &["--settings-set", &format!("{key}={bad_cli}")]);
        assert_eq!(snapshot_studio(), before, "CLI mutated studio.json on {key}={bad_cli}");

        let _ = server.fails("settings_set", json!({"key": key, "value": bad_json}));
        assert_eq!(snapshot_studio(), before, "MCP settings_set mutated studio.json on {key}={bad_json}");

        let _ = server.rpc_fails("settings.set", json!({"key": key, "value": bad_json}));
        assert_eq!(snapshot_studio(), before, "dotted settings.set mutated studio.json on {key}={bad_json}");
    }

    // 4. Valid saved operation_defaults persist cleanly through CLI, MCP settings_set,
    //    and dotted settings.set and apply cleanly across all four actions without error.
    let valid_cli = r##"{"layout":"3x3","width":960,"height":540,"border_width":6,"guide_color":"#00FF00","guide_opacity":0.5}"##;
    let _ = cli_ok(&data, &["--settings-set", &format!("multiview_grid={valid_cli}")]);
    let status = server.call("multiview_grid", json!({"action": "status"}));
    assert_eq!(status["layout"], "3x3");
    assert_eq!(status["width"], 960);
    assert_eq!(status["height"], 540);
    let layouts = server.call("multiview_grid", json!({"action": "layouts"}));
    assert_eq!(layouts["width"], 960);
    assert_eq!(layouts["height"], 540);

    let valid_mcp = r##"{"layout":"4x4","width":640,"height":360,"border_width":5,"guide_color":"#FF00FF","guide_opacity":0.8}"##;
    let _ = server.call("settings_set", json!({"key": "multiview_grid", "value": valid_mcp}));
    let status = cli_ok(&data, &["--multiview-grid", "status"]);
    assert_eq!(status["layout"], "4x4");
    assert_eq!(status["width"], 640);

    let valid_dotted = r##"{"layout":"2x2","width":320,"height":180,"border_width":3,"guide_color":"#00FFFF","guide_opacity":1.0}"##;
    let set_res = server.rpc("settings.set", json!({"key": "multiview_grid", "value": valid_dotted}));
    assert_eq!(set_res["key"], "multiview_grid");

    let source = scratch.path().join("src.ppm");
    write_ppm(&source, 32, 16, [0, 0, 0]);
    let safe_out = scratch.path().join("safe-from-defaults.png");
    let safe = server.call(
        "multiview_grid",
        json!({
            "action": "safe_areas",
            "source": source.display().to_string(),
            "output": safe_out.display().to_string(),
        }),
    );
    assert_eq!(safe["guide_color"], "#00FFFF");
    assert_eq!(safe["guide_opacity"], 1.0);
    let render_out = scratch.path().join("render-from-defaults.png");
    let render = server.call(
        "multiview_grid",
        json!({
            "action": "render",
            "scenes": [{"color": "#FF0000"}],
            "output": render_out.display().to_string(),
        }),
    );
    assert_eq!(render["layout"], "2x2");
    assert_eq!(render["width"], 320);
    assert_eq!(render["height"], 180);
    assert_eq!(render["border_width"], 3);
}

#[test]
fn operations_dzv3_declares_multiview_grid_with_valid_canonical_digest() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("operations.dzv3 reads");
    let doc: Value = serde_json::from_str(&raw).expect("operations.dzv3 parses");
    assert!(
        doc.pointer("/controls/multiview_grid").is_some(),
        "operations.dzv3 must declare multiview_grid"
    );
    let declared = doc["content_digest"]
        .as_str()
        .expect("operations.dzv3 declares content_digest");
    let mut body = doc.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical serde serialization");
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let computed = format!(
        "sha256:{}",
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match canonical serde key-sorted sha256"
    );
}

#[test]
fn cli_and_mcp_enforce_overwrite_protection_path_traversal_oversized_scene_and_png_bomb_caps() {
    let scratch = Scratch::new("p1-p2-security");
    let data = scratch.data();
    seed_settings(&data, None);
    let work = scratch.path().join("work");
    let outside = scratch.path().join("outside");
    fs::create_dir_all(&work).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let server = Server::start(&data);
    let _ = server.handshake();

    let camera = work.join("camera.ppm");
    write_ppm(&camera, 16, 8, [0x20, 0x60, 0xA0]);
    let camera_bytes = fs::read(&camera).unwrap();

    // 1. P1-1: Overwrite refusal on CLI and MCP (existing file, output == source, and symlinks).
    let existing = work.join("keep.png");
    fs::write(&existing, b"keep-me-intact").unwrap();

    let err_cli = cli_fails(
        &data,
        &[
            "--multiview-grid",
            "render",
            &json!({
                "layout": "2x2",
                "width": 64,
                "height": 36,
                "scenes": [{"color": "#FF0000"}],
                "output": existing.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err_cli.contains("already exists"), "{err_cli}");
    assert_eq!(fs::read(&existing).unwrap(), b"keep-me-intact");

    let err_mcp = server.fails(
        "multiview_grid",
        json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"color": "#FF0000"}],
            "output": existing.display().to_string(),
            "overwrite": false,
        }),
    );
    assert!(err_mcp.contains("already exists"), "{err_mcp}");
    assert_eq!(fs::read(&existing).unwrap(), b"keep-me-intact");

    // safe_areas refuses output == source on both CLI and MCP unless overwrite: true is passed.
    let err_same_cli = cli_fails(
        &data,
        &[
            "--multiview-grid",
            "safe_areas",
            &json!({
                "source": camera.display().to_string(),
                "output": camera.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err_same_cli.contains("already exists"), "{err_same_cli}");
    assert_eq!(fs::read(&camera).unwrap(), camera_bytes);

    let err_same_mcp = server.fails(
        "multiview_grid",
        json!({
            "action": "safe_areas",
            "source": camera.display().to_string(),
            "output": camera.display().to_string(),
        }),
    );
    assert!(err_same_mcp.contains("already exists"), "{err_same_mcp}");
    assert_eq!(fs::read(&camera).unwrap(), camera_bytes);

    // Explicit overwrite: true succeeds on both CLI and MCP.
    let replaced = server.call(
        "multiview_grid",
        json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"color": "#00FF00"}],
            "output": existing.display().to_string(),
            "overwrite": true,
        }),
    );
    assert_eq!(replaced["format"], "png");
    let decoded = multiview_grid::decode_png_file(&existing).expect("overwritten PNG decodes");
    assert_eq!((decoded.width, decoded.height), (64, 36));

    let victim = work.join("victim.ppm");
    fs::write(&victim, &camera_bytes).unwrap();
    let in_place = cli_ok(
        &data,
        &[
            "--multiview-grid",
            "safe_areas",
            &json!({
                "source": victim.display().to_string(),
                "output": victim.display().to_string(),
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(in_place["format"], "ppm");

    // 2. P1-2: '..' path traversal and symlink escapes are rejected on CLI and MCP with 0 bytes written.
    let dotdot_abs = format!("{}/../outside/dotdot.png", work.display());
    for bad_out in ["../outside_rel.png", "sub/../../outside_rel2.png", dotdot_abs.as_str()] {
        let err1 = cli_fails(
            &data,
            &[
                "--multiview-grid",
                "render",
                &json!({
                    "layout": "2x2",
                    "width": 64,
                    "height": 36,
                    "scenes": [{"color": "#FF0000"}],
                    "output": bad_out,
                    "overwrite": true,
                })
                .to_string(),
            ],
        );
        assert!(err1.contains("Path traversal"), "{bad_out}: {err1}");

        let err2 = server.fails(
            "multiview_grid",
            json!({
                "action": "safe_areas",
                "source": camera.display().to_string(),
                "output": bad_out,
                "overwrite": true,
            }),
        );
        assert!(err2.contains("Path traversal"), "{bad_out}: {err2}");
    }

    #[cfg(unix)]
    {
        let sym_target = outside.join("sym_victim.png");
        fs::write(&sym_target, b"do-not-touch").unwrap();
        let sym_link = work.join("sym_link.png");
        std::os::unix::fs::symlink(&sym_target, &sym_link).unwrap();
        for ov in [false, true] {
            let err_cli_sym = cli_fails(
                &data,
                &[
                    "--multiview-grid",
                    "render",
                    &json!({
                        "layout": "2x2",
                        "width": 64,
                        "height": 36,
                        "scenes": [{"color": "#FF0000"}],
                        "output": sym_link.display().to_string(),
                        "overwrite": ov,
                    })
                    .to_string(),
                ],
            );
            assert!(err_cli_sym.to_ascii_lowercase().contains("symlink"), "{err_cli_sym}");

            let err_mcp_sym = server.fails(
                "multiview_grid",
                json!({
                    "action": "render",
                    "layout": "2x2",
                    "width": 64,
                    "height": 36,
                    "scenes": [{"color": "#FF0000"}],
                    "output": sym_link.display().to_string(),
                    "overwrite": ov,
                }),
            );
            assert!(err_mcp_sym.to_ascii_lowercase().contains("symlink"), "{err_mcp_sym}");
            assert_eq!(fs::read(&sym_target).unwrap(), b"do-not-touch");
        }

        let sym_dir = work.join("sym_dir");
        std::os::unix::fs::symlink(&outside, &sym_dir).unwrap();
        let escaped_file = sym_dir.join("via_dir.png");
        let err_dir = server.fails(
            "multiview_grid",
            json!({
                "action": "render",
                "layout": "2x2",
                "width": 64,
                "height": 36,
                "scenes": [{"color": "#FF0000"}],
                "output": escaped_file.display().to_string(),
                "overwrite": true,
            }),
        );
        assert!(err_dir.to_ascii_lowercase().contains("symlink"), "{err_dir}");
        assert!(!outside.join("via_dir.png").exists());
    }

    // 3. P2-1: Oversized pattern scene, oversized PPM header, and R16 memory_budget ceiling enforcement.
    let never_out = work.join("never_written.png");
    let err_pattern = server.fails(
        "multiview_grid",
        json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"pattern": "bars", "width": 16384, "height": 16384}],
            "output": never_out.display().to_string(),
        }),
    );
    assert!(err_pattern.contains("exceed maximum budget"), "{err_pattern}");
    assert!(!never_out.exists());

    let huge_ppm = work.join("huge.ppm");
    fs::write(&huge_ppm, b"P6\n20000 1\n255\n").unwrap();
    let err_ppm_cli = cli_fails(
        &data,
        &[
            "--multiview-grid",
            "safe_areas",
            &json!({
                "source": huge_ppm.display().to_string(),
                "output": never_out.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err_ppm_cli.contains("exceed maximum edge"), "{err_ppm_cli}");
    assert!(!never_out.exists());

    // Configure R16 memory_budget ceiling to 8 MiB and verify a 3840x2160 scene (~33 MiB RGBA) is refused cleanly.
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=8388608"]);
    let err_r16 = cli_fails(
        &data,
        &[
            "--multiview-grid",
            "render",
            &json!({
                "layout": "2x2",
                "width": 64,
                "height": 36,
                "scenes": [{"pattern": "bars", "width": 3840, "height": 2160}],
                "output": never_out.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err_r16.contains("memory budget"), "{err_r16}");
    assert!(!never_out.exists());
    // Restore automatic ceiling.
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=0"]);

    // 4. P2-2: PNG decompression bomb (1x1 RGB IHDR + 16384-byte deflate block) refused on CLI and MCP.
    let bomb_png = work.join("bomb.png");
    let raw_zeros = vec![0u8; 16_384];
    let mut zlib = vec![0x78, 0x01, 0x01]; // final stored block
    zlib.extend_from_slice(&(16_384u16).to_le_bytes());
    zlib.extend_from_slice(&(!16_384u16).to_le_bytes());
    zlib.extend_from_slice(&raw_zeros);
    // Adler-32 of 16384 zero bytes: a = 1, b = 16384 % 65521 = 16384.
    let adler = (16_384u32 << 16) | 1u32;
    zlib.extend_from_slice(&adler.to_be_bytes());
    let crc_for = |kind: &[u8; 4], payload: &[u8]| -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in kind.iter().chain(payload.iter()) {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            }
        }
        !c
    };
    let push_chunk = |out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]| {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc_for(kind, payload).to_be_bytes());
    };
    let mut bomb_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2; // 1x1 RGB -> 4 bytes max raw scanline data
    push_chunk(&mut bomb_bytes, b"IHDR", &ihdr);
    push_chunk(&mut bomb_bytes, b"IDAT", &zlib);
    push_chunk(&mut bomb_bytes, b"IEND", &[]);
    fs::write(&bomb_png, &bomb_bytes).unwrap();

    let err_bomb_cli = cli_fails(
        &data,
        &[
            "--multiview-grid",
            "safe_areas",
            &json!({
                "source": bomb_png.display().to_string(),
                "output": never_out.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err_bomb_cli.contains("exceeds declared image data cap"), "{err_bomb_cli}");
    assert!(!never_out.exists());

    let err_bomb_mcp = server.fails(
        "multiview_grid",
        json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"source": bomb_png.display().to_string()}],
            "output": never_out.display().to_string(),
        }),
    );
    assert!(err_bomb_mcp.contains("exceeds declared image data cap"), "{err_bomb_mcp}");
    assert!(!never_out.exists());
}
