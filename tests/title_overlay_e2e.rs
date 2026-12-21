//! End-to-end proof for the text, lower-third and broadcast title overlay
//! engine.
//!
//! Every check drives the shipped binary the way a user or an MCP client
//! does: the `--title-overlay` command line operation and the `--serve` RPC
//! surface. `ffmpeg` only produces the picture fixtures handed to the engine;
//! the engine itself starts no program.

use std::fs;
use std::io::BufRead;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// A fresh scratch folder for one run of this suite, removed on drop.
struct Scratch {
    folder: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let mut folder = std::env::temp_dir();
        folder.push(format!("title-overlay-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).expect("create a scratch folder");
        Self { folder }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.folder.join(name)
    }

    fn data(&self) -> PathBuf {
        self.path("data")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", self.data());
        command.args(args);
        command.current_dir(&self.folder);
        command
    }

    fn cli(&self, arguments: Value) -> Value {
        let text = self
            .command(&["--title-overlay", &arguments.to_string()])
            .output()
            .expect("run the engine command line");
        assert!(
            text.status.success(),
            "the engine refused a valid title: {}\n{}",
            String::from_utf8_lossy(&text.stderr),
            String::from_utf8_lossy(&text.stdout)
        );
        serde_json::from_slice(&text.stdout).expect("the engine printed JSON")
    }

    fn cli_refusal(&self, arguments: Value) -> String {
        let text = self
            .command(&["--title-overlay", &arguments.to_string()])
            .output()
            .expect("run the engine command line");
        assert!(
            !text.status.success(),
            "the engine accepted a bad title: {}",
            String::from_utf8_lossy(&text.stdout)
        );
        String::from_utf8_lossy(&text.stderr).trim().to_string()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

/// One `--serve` process, driven over the streamable HTTP transport.
struct Server {
    child: Child,
    url: String,
    key: String,
}

impl Server {
    fn start(scratch: &Scratch, tag: &str) -> Self {
        // The serve surface only starts once MCP is switched on in Connections,
        // and that switch lives in the tenth row of the settings file.
        fs::create_dir_all(scratch.data()).expect("create the data folder");
        fs::write(
            scratch.data().join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("write the connections settings");
        let port = reserve_port(tag);
        let mut child = scratch
            .command(&["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .expect("start the engine");
        let mut stdout = std::io::BufReader::new(child.stdout.take().expect("the engine stdout"));
        let deadline = Instant::now() + Duration::from_secs(120);
        let url = loop {
            let mut line = String::new();
            if stdout.read_line(&mut line).unwrap_or(0) == 0 {
                panic!("the engine closed stdout before printing its endpoint");
            }
            let trimmed = line.trim().to_string();
            if trimmed.starts_with("http://") {
                break trimmed.to_string();
            }
            assert!(
                Instant::now() < deadline,
                "the engine never printed its endpoint: {trimmed}"
            );
        };
        let key_path = scratch.data().join("harness-v2.key");
        let deadline = Instant::now() + Duration::from_secs(120);
        let key = loop {
            match fs::read_to_string(&key_path) {
                Ok(value) => break value.trim().to_string(),
                Err(_) => {
                    assert!(
                        Instant::now() < deadline,
                        "the authentication key never appeared"
                    );
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        };
        Self { child, url, key }
    }

    fn rpc(&self, body: Value) -> Value {
        let request = serde_json::to_string(&body).expect("serialise the request");
        let response = Command::new("curl")
            .args([
                "-sS",
                "--max-time",
                "120",
                "-X",
                "POST",
                &self.url,
                "-H",
                "content-type: application/json",
                "-H",
                "accept: application/json, text/event-stream",
                "-H",
                &format!("authorization: Bearer {}", self.key),
                "--data",
                &request,
            ])
            .output()
            .expect("run curl");
        assert!(
            response.status.success(),
            "curl failed: {}",
            String::from_utf8_lossy(&response.stderr)
        );
        let text = String::from_utf8_lossy(&response.stdout).into_owned();
        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                return serde_json::from_str(data).expect("parse the server event");
            }
        }
        serde_json::from_str(&text).expect("parse the server reply")
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let reply = self.rpc(json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }));
        assert!(
            reply["result"]["isError"] != true,
            "the served call was refused: {reply}"
        );
        let text = reply["result"]["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool JSON result")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Bind a port, report it, and release it for the server to claim.
fn reserve_port(_tag: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind an ephemeral port");
    let port = listener.local_addr().expect("read the port").port();
    drop(listener);
    port.to_string()
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

/// Split a PNG into its chunks, checking the signature and every CRC.
fn png_chunks(bytes: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    assert!(bytes.len() > 8, "a PNG needs a header");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "not a PNG signature");
    let mut chunks = Vec::new();
    let mut at = 8usize;
    while at + 12 <= bytes.len() {
        let length =
            u32::from_be_bytes(bytes[at..at + 4].try_into().expect("a chunk length")) as usize;
        let kind: [u8; 4] = bytes[at + 4..at + 8].try_into().expect("a chunk kind");
        assert!(at + 12 + length <= bytes.len(), "a chunk runs past the file");
        let data = bytes[at + 8..at + 8 + length].to_vec();
        let stored = u32::from_be_bytes(bytes[at + 8 + length..at + 12 + length].try_into().expect("a CRC"));
        assert_eq!(stored, crc32(&bytes[at + 4..at + 8 + length]), "the {kind:?} CRC is wrong");
        at += 12 + length;
        chunks.push((kind, data));
        if kind == *b"IEND" {
            break;
        }
    }
    assert_eq!(&bytes[at..], b"", "bytes follow the IEND chunk");
    chunks
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

/// Read a PNG back as width, height and one RGBA tuple per pixel. The engine
/// writes stored DEFLATE blocks, so inflating only has to walk the block
/// headers and confirm the Adler checksum.
fn png_pixels(bytes: &[u8]) -> (usize, usize, Vec<[u8; 4]>) {
    let chunks = png_chunks(bytes);
    let header = chunks
        .iter()
        .find(|(kind, _)| kind == b"IHDR")
        .map(|(_, data)| data.clone())
        .expect("a PNG carries an IHDR chunk");
    assert_eq!(header.len(), 13, "an IHDR chunk is thirteen bytes");
    let width = u32::from_be_bytes(header[0..4].try_into().expect("width")) as usize;
    let height = u32::from_be_bytes(header[4..8].try_into().expect("height")) as usize;
    assert_eq!(header[8], 8, "the picture is not eight bit per channel");
    assert_eq!(header[9], 6, "the picture is not RGBA");

    let mut stream = Vec::new();
    for (kind, data) in &chunks {
        if kind == b"IDAT" {
            stream.extend_from_slice(data);
        }
    }
    assert!(!stream.is_empty(), "a PNG carries no picture data");
    assert_eq!(stream[0], 0x78, "the DEFLATE window is not supported");
    let stored: Vec<u8> = {
        let mut raw = Vec::new();
        let mut at = 2usize;
        loop {
            assert!(at + 5 <= stream.len(), "the DEFLATE stream is truncated");
            let final_block = stream[at] & 1 == 1;
            assert_eq!(stream[at] >> 1 & 0b11, 0b00, "the block is not stored");
            let length = u16::from_le_bytes([stream[at + 1], stream[at + 2]]) as usize;
            let complement = u16::from_le_bytes([stream[at + 3], stream[at + 4]]);
            assert_eq!(complement, !length as u16, "a stored block header is corrupt");
            at += 5;
            assert!(at + length <= stream.len(), "a stored block is truncated");
            raw.extend_from_slice(&stream[at..at + length]);
            at += length;
            if final_block {
                break;
            }
        }
        let adler = u32::from_be_bytes(stream[at..at + 4].try_into().expect("an Adler checksum"));
        let (mut a, mut b) = (1u32, 0u32);
        for byte in &raw {
            a = (a + u32::from(*byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        assert_eq!(adler, (b << 16) | a, "the picture data fails its checksum");
        raw
    };
    assert_eq!(
        stored.len(),
        height * (width * 4 + 1),
        "the picture data does not match the IHDR dimensions"
    );
    let mut pixels = Vec::with_capacity(width * height);
    for row in stored.chunks(width * 4 + 1) {
        assert_eq!(row[0], 0, "the row filter is not none");
        for pixel in row[1..].chunks_exact(4) {
            pixels.push([pixel[0], pixel[1], pixel[2], pixel[3]]);
        }
    }
    assert_eq!(pixels.len(), width * height, "the picture has the wrong pixel count");
    (width, height, pixels)
}

/// Decode every picture of a clip to twenty-four bit RGB, one frame after
/// another, with the reference decoder.
fn decode_rgb24(path: &Path, width: usize, height: usize) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path.to_str().expect("a UTF-8 path"),
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .expect("the reference decoder must be available in the test environment");
    assert!(
        out.status.success(),
        "the decoder refused {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let frame = width * height * 3;
    assert!(
        out.stdout.len() >= frame && out.stdout.len() % frame == 0,
        "the decoded clip holds {} bytes, not whole {frame} byte frames",
        out.stdout.len()
    );
    out.stdout
}

/// Produce a real H.264 picture the engine can read.
fn fixture_video(scratch: &Scratch, name: &str) -> PathBuf {
    let path = scratch.path(name);
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x223344:s=320x180:r=25",
            "-frames:v",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            path.to_str().expect("a UTF-8 path"),
        ])
        .output()
        .expect("the reference encoder must be available in the test environment");
    assert!(
        out.status.success(),
        "the fixture encoder failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(path.is_file(), "the fixture was not written");
    path
}

// ---------------------------------------------------------------------------
// render_image
// ---------------------------------------------------------------------------

/// A rendered title is a real PNG whose lettering lands where the receipt
/// says it does.
#[test]
fn render_image_writes_a_real_png_with_glyph_pixels_in_the_expected_box() {
    let scratch = Scratch::new("render-image");
    let output = scratch.path("headline.png");
    let receipt = scratch.cli(json!({
        "action": "render_image",
        "headline": "BREAKING NEWS",
        "subtitle": "Correspondent reporting live",
        "width": 640,
        "height": 200,
        "align_x": "left",
        "align_y": "top",
        "output": output.display().to_string(),
    }));

    assert_eq!(receipt["action"], "render_image");
    assert_eq!(receipt["width"], 640);
    assert_eq!(receipt["height"], 200);
    assert!(
        receipt["covered_pixels"].as_u64().is_some_and(|count| count > 0),
        "the render drew no lettering: {receipt}"
    );
    assert!(
        receipt["line_count"].as_u64().is_some_and(|lines| lines >= 2),
        "a headline and a subtitle must render as two lines: {receipt}"
    );
    let boxes = receipt["boxes"].as_array().expect("a list of boxes");
    assert!(!boxes.is_empty(), "the receipt reported no boxes: {receipt}");

    let bytes = fs::read(&output).expect("read the rendered picture");
    let (width, height, pixels) = png_pixels(&bytes);
    assert_eq!((width, height), (640, 200), "the PNG header lies about size");

    // Every reported box must hold real, opaque lettering pixels.
    let mut total_lettering = 0usize;
    for boxed in boxes {
        let box_ = &boxed["box"];
        let x = box_["x"].as_f64().expect("a box x").floor() as usize;
        let y = box_["y"].as_f64().expect("a box y").floor() as usize;
        let box_width = box_["width"].as_f64().expect("a box width").ceil() as usize;
        let box_height = box_["height"].as_f64().expect("a box height").ceil() as usize;
        assert!(x < width && y < height, "a reported box falls off the picture");
        let last_x = (x + box_width).min(width);
        let last_y = (y + box_height).min(height);
        let mut opaque = 0usize;
        for row in y..last_y {
            for pixel in &pixels[row * width + x..row * width + last_x] {
                if pixel[3] > 0 {
                    opaque += 1;
                }
            }
        }
        assert!(opaque > 0, "the box {boxed} holds no rendered pixels");
        total_lettering += opaque;
    }
    assert!(
        total_lettering >= receipt["covered_pixels"].as_u64().expect("a pixel count") as usize,
        "the receipt over-counts the lettering it drew"
    );

    // The picture is transparent outside the lettering, so an opaque render
    // is only possible where the engine said it would draw.
    let opaque_total = pixels.iter().filter(|pixel| pixel[3] > 0).count();
    assert_eq!(
        opaque_total,
        receipt["covered_pixels"].as_u64().expect("a pixel count") as usize,
        "the PNG and the receipt disagree about how much was drawn"
    );
}

/// An opaque background fills the whole picture, and the safe margins are
/// reported and honoured.
#[test]
fn render_image_honours_the_opaque_background_and_the_safe_margins() {
    let scratch = Scratch::new("safe-margins");
    let output = scratch.path("opaque.png");
    let receipt = scratch.cli(json!({
        "action": "render_image",
        "headline": "CHANNEL NINE",
        "mode": "static_title",
        "width": 400,
        "height": 240,
        "opaque": true,
        "background_color": "#102030",
        "align_y": "bottom",
        "title_safe": 0.1,
        "action_safe": 0.05,
        "output": output.display().to_string(),
    }));
    assert_eq!(receipt["action"], "render_image");

    let (_, _, pixels) = png_pixels(&fs::read(&output).expect("read the picture"));
    assert!(
        pixels.iter().all(|pixel| pixel[3] == 255),
        "an opaque render must cover every pixel"
    );
    assert!(
        pixels[0] == [0x10, 0x20, 0x30, 255],
        "the first pixel is not the requested background: {:?}",
        pixels[0]
    );

    let preview = scratch.cli(json!({
        "action": "preview",
        "headline": "CHANNEL NINE",
        "mode": "static_title",
        "width": 400,
        "height": 240,
        "align_y": "bottom",
        "title_safe": 0.1,
        "action_safe": 0.05,
    }));
    assert_eq!(preview["title_safe"]["height"], 192, "a ten percent inset halves the height");
    assert_eq!(preview["action_safe"]["height"], 216);
    assert_eq!(
        preview["inside_title_safe"], true,
        "lettering escaped the title safe area: {preview}"
    );
    assert_eq!(
        preview["inside_action_safe"], true,
        "lettering escaped the action safe area: {preview}"
    );
}

// ---------------------------------------------------------------------------
// burn_video
// ---------------------------------------------------------------------------

/// A burned lower third lands inside a real MP4 and moves real pixels.
#[test]
fn burn_video_composites_a_lower_third_into_a_real_mp4() {
    let scratch = Scratch::new("burn-mp4");
    let source = fixture_video(&scratch, "fixture.mp4");
    let output = scratch.path("burned");
    let receipt = scratch.cli(json!({
        "action": "burn_video",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "headline": "BREAKING NEWS",
        "subtitle": "Correspondent reporting live",
        "mode": "lower_third",
        "start_seconds": 0.0,
        "end_seconds": 1.0,
        "format": "mp4",
    }));

    assert_eq!(receipt["action"], "burn_video");
    assert_eq!(receipt["container"], "mp4");
    assert_eq!(receipt["frames"], 10, "every picture frame must be rewritten");
    assert_eq!(
        receipt["composited_frames"], 10,
        "the whole window covers the fixture: {receipt}"
    );
    assert!(
        receipt["overlay_pixel_difference"].as_f64().is_some_and(|value| value > 0.0),
        "the burn measured no change inside the overlay: {receipt}"
    );
    assert!(
        receipt["bytes"].as_u64().is_some_and(|bytes| bytes > 1_024),
        "the container is empty: {receipt}"
    );

    let burned = scratch.path("burned.mp4");
    assert!(burned.is_file(), "the burn produced no MP4");
    let bytes = fs::read(&burned).expect("read the burned container");
    assert_eq!(&bytes[4..8], b"ftyp", "the burn is not an ISO base media file");
    assert!(
        bytes.windows(4).any(|window| window == b"moov"),
        "the burned MP4 carries no movie header"
    );
    assert!(
        bytes.windows(4).any(|window| window == b"mdat"),
        "the burned MP4 carries no media data"
    );

    // The burned picture really differs from the fixture where the title is.
    // Frame nine is the most opaque moment of the fade, so it carries the
    // whole title.
    let stride = 320 * 180 * 3;
    let source_pixels = decode_rgb24(&source, 320, 180);
    let burned_pixels = decode_rgb24(&burned, 320, 180);
    let (inside, outside) = differing_pixels(
        &source_pixels[9 * stride..10 * stride],
        &burned_pixels[9 * stride..10 * stride],
        &receipt["overlay"],
    );
    assert!(
        inside > 0,
        "no pixel changed inside the reported overlay boxes"
    );
    assert!(
        inside > outside,
        "the change is not concentrated in the overlay: {inside} inside, {outside} outside"
    );
}

/// The same burn lands in Matroska and QuickTime, each with its own magic.
#[test]
fn burn_video_writes_the_mkv_and_mov_containers() {
    let scratch = Scratch::new("burn-containers");
    let source = fixture_video(&scratch, "fixture.mp4");
    for (format, magic) in [
        ("mkv", &[0x1au8, 0x45, 0xdf, 0xa3][..]),
        ("mov", &b"ftypqt  "[..]),
    ] {
        let output = scratch.path(&format!("burned-{format}"));
        let receipt = scratch.cli(json!({
            "action": "burn_video",
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "headline": "LIVE TICKER - markets open higher as the session begins",
            "mode": "ticker",
            "start_seconds": 0.0,
            "end_seconds": 1.0,
            "format": format,
        }));
        assert_eq!(receipt["action"], "burn_video");
        assert_eq!(receipt["container"], format, "the engine wrote the wrong container");
        assert_eq!(receipt["composited_frames"], 10);
        assert!(
            receipt["overlay_pixel_difference"].as_f64().is_some_and(|value| value > 0.0),
            "the {format} burn measured no change: {receipt}"
        );

        let written = scratch.path(&format!("burned-{format}.{format}"));
        assert!(written.is_file(), "the {format} burn produced no file");
        let bytes = fs::read(&written).expect("read the burned container");
        assert!(
            bytes.windows(magic.len()).any(|window| window == magic),
            "the {format} file carries the wrong magic"
        );
        assert!(bytes.len() > 1_024, "the {format} container is empty");
    }
}

/// A crawl that never enters its window leaves every picture untouched.
#[test]
fn burn_video_outside_its_window_composites_nothing() {
    let scratch = Scratch::new("burn-outside");
    let source = fixture_video(&scratch, "fixture.mp4");
    let output = scratch.path("quiet");
    let receipt = scratch.cli(json!({
        "action": "burn_video",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "headline": "OUT OF WINDOW",
        "mode": "static_title",
        "start_seconds": 90.0,
        "end_seconds": 91.0,
        "format": "mp4",
    }));
    assert_eq!(receipt["composited_frames"], 0, "a frame was burned outside the window");
    assert_eq!(
        receipt["overlay_pixel_difference"], 0,
        "an untouched window still measured a change"
    );
    assert_eq!(receipt["frames"], 10);
    assert!(fs::metadata(scratch.path("quiet.mp4")).is_ok(), "no container was written");
}

// ---------------------------------------------------------------------------
// persisted settings
// ---------------------------------------------------------------------------

/// A persisted `title_overlay.*` setting is the default a request that omits
/// the field falls back to.
#[test]
fn persisted_settings_supply_the_defaults_a_request_omits() {
    let changed = Scratch::new("persisted-changed");
    let stock = Scratch::new("persisted-stock");
    for key in [
        "title_overlay.font_size=120",
        "title_overlay.text_color=#ff8800",
        "title_overlay.title_safe=0.2",
        "title_overlay.format=mkv",
    ] {
        let out = changed
            .command(&["--settings-set", key])
            .output()
            .expect("write a persisted setting");
        assert!(
            out.status.success(),
            "the settings write failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let described = changed
        .command(&["--settings-get", "title_overlay.font_size"])
        .output()
        .expect("read a persisted setting");
    assert!(
        described.status.success(),
        "the registry does not know the new key: {}",
        String::from_utf8_lossy(&described.stderr)
    );
    let described: Value = serde_json::from_slice(&described.stdout).expect("the setting JSON");
    assert_eq!(described["key"], "title_overlay.font_size");
    assert_eq!(described["value"], 120);
    assert_ne!(
        described["origin"], "BuiltInDefault",
        "the persisted font size did not take: {described}"
    );

    let request = json!({
        "action": "preview",
        "headline": "DEFAULTS",
        "width": 640,
        "height": 200,
        "align_y": "top",
    });
    let with_settings = changed.cli(request.clone());
    let without_settings = stock.cli(request);

    let headline_height = |receipt: &Value| {
        receipt["plan"]["boxes"]
            .as_array()
            .expect("a list of boxes")
            .iter()
            .find(|boxed| boxed["role"] == "headline")
            .and_then(|boxed| boxed["box"]["height"].as_f64())
            .expect("a headline box")
    };
    let changed_height = headline_height(&with_settings);
    let stock_height = headline_height(&without_settings);
    assert!(
        changed_height > stock_height,
        "a persisted font size of 120 did not enlarge the lettering: \
         {changed_height} against the stock {stock_height}"
    );
    assert!(
        (changed_height / stock_height) > 1.5,
        "the persisted font size moved the lettering too little: \
         {changed_height} against the stock {stock_height}"
    );

    assert_eq!(
        with_settings["text_color"], "#ff8800ff",
        "a persisted text colour did not reach the render"
    );
    assert_eq!(
        without_settings["text_color"], "#ffffffff",
        "the stock text colour moved"
    );
    assert_eq!(
        with_settings["title_safe"]["height"], 120,
        "a persisted title safe margin did not reach the geometry"
    );
    assert_eq!(
        without_settings["title_safe"]["height"], 180,
        "the stock title safe margin moved"
    );

    let status = changed.cli(json!({"action": "status"}));
    for key in ["font_size", "text_color", "title_safe", "format"] {
        let entry = &status["defaults"][key];
        assert!(
            entry["origin"].as_str().is_some_and(|origin| origin != "BuiltInDefault"),
            "the {key} default is still built in: {entry}"
        );
    }
    assert_eq!(status["defaults"]["font_size"]["value"], 120);
    assert_eq!(status["defaults"]["format"]["value"], "mkv");

    // The persisted container is the one a burn-in request without a format
    // lands in.
    let source = fixture_video(&changed, "fixture.mp4");
    let receipt = changed.cli(json!({
        "action": "burn_video",
        "source": source.display().to_string(),
        "output": changed.path("persisted").display().to_string(),
        "headline": "PERSISTED",
        "mode": "static_title",
        "start_seconds": 0.0,
        "end_seconds": 1.0,
    }));
    assert_eq!(
        receipt["container"], "mkv",
        "the persisted format did not choose the container: {receipt}"
    );
    assert!(changed.path("persisted.mkv").is_file());
}

// ---------------------------------------------------------------------------
// refusals
// ---------------------------------------------------------------------------

/// Bad geometry, bad lettering, bad colours and an unknown container are each
/// refused by name.
#[test]
fn invalid_parameters_return_explicit_refusals() {
    let scratch = Scratch::new("refusals");
    let source = fixture_video(&scratch, "fixture.mp4");

    let zero_width = scratch.cli_refusal(json!({
        "action": "preview",
        "headline": "TOO SMALL",
        "width": 0,
    }));
    assert!(
        zero_width.contains("width"),
        "the zero width refusal does not name the field: {zero_width}"
    );

    let zero_height = scratch.cli_refusal(json!({
        "action": "render_image",
        "headline": "TOO SMALL",
        "height": 0,
        "output": scratch.path("zero.png").display().to_string(),
    }));
    assert!(
        zero_height.contains("height"),
        "the zero height refusal does not name the field: {zero_height}"
    );

    let empty_text = scratch.cli_refusal(json!({
        "action": "preview",
        "headline": "   ",
    }));
    assert!(
        empty_text.contains("headline"),
        "the empty lettering refusal does not name the field: {empty_text}"
    );

    let bad_colour = scratch.cli_refusal(json!({
        "action": "preview",
        "headline": "COLOUR",
        "text_color": "chartreuse-ish",
    }));
    assert!(
        bad_colour.contains("text_color") && bad_colour.contains("colour"),
        "the bad colour refusal does not name the field: {bad_colour}"
    );

    let bad_background = scratch.cli_refusal(json!({
        "action": "render_image",
        "headline": "COLOUR",
        "background_color": "#12xz99",
        "output": scratch.path("bad.png").display().to_string(),
    }));
    assert!(
        bad_background.contains("background_color"),
        "the bad background refusal does not name the field: {bad_background}"
    );

    let bad_container = scratch.cli_refusal(json!({
        "action": "burn_video",
        "source": source.display().to_string(),
        "output": scratch.path("bad-container").display().to_string(),
        "headline": "CONTAINER",
        "format": "avi",
    }));
    assert!(
        bad_container.contains("format") || bad_container.contains("container"),
        "the unsupported container refusal does not name the field: {bad_container}"
    );

    let bad_action = scratch.cli_refusal(json!({
        "action": "teleport",
        "headline": "NOWHERE",
    }));
    assert!(
        bad_action.contains("teleport"),
        "the unknown action refusal does not name the action: {bad_action}"
    );

    let missing_action = scratch.cli_refusal(json!({"headline": "NO ACTION"}));
    assert!(
        missing_action.contains("action"),
        "the missing action refusal does not name the field: {missing_action}"
    );

    // A refusal leaves nothing behind.
    assert!(
        !scratch.path("zero.png").exists(),
        "a refused render still wrote a picture"
    );
    assert!(
        !scratch.path("bad.png").exists(),
        "a refused render still wrote a picture"
    );
}

// ---------------------------------------------------------------------------
// the served surface
// ---------------------------------------------------------------------------

/// The same engine answers over the served RPC surface, and the served tool
/// description carries the new operation's actions and fields.
#[test]
fn the_served_rpc_surface_renders_and_burns_titles() {
    let scratch = Scratch::new("served");
    let server = Server::start(&scratch, "title-overlay");

    let tools = server.rpc(json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
    }));
    let tool = tools["result"]["tools"]
        .as_array()
        .expect("a tool list")
        .iter()
        .find(|tool| tool["name"] == "title_overlay")
        .cloned()
        .expect("the served surface offers no title_overlay tool");
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["render_image", "burn_video", "preview", "presets", "status"]),
        "the served tool does not advertise the engine's actions: {tool}"
    );
    for field in ["headline", "font_size", "text_color", "format", "source", "output"] {
        assert!(
            schema["properties"][field].is_object(),
            "the served tool does not advertise {field}: {tool}"
        );
    }

    let output = scratch.path("served.png");
    let receipt = server.call(
        "title_overlay",
        json!({
            "action": "render_image",
            "headline": "SERVED TITLE",
            "width": 480,
            "height": 160,
            "output": output.display().to_string(),
        }),
    );
    assert_eq!(receipt["action"], "render_image");
    assert_eq!(receipt["output"], output.display().to_string());
    assert!(
        receipt["covered_pixels"].as_u64().is_some_and(|count| count > 0),
        "the served render drew no lettering: {receipt}"
    );
    let (_, _, pixels) = png_pixels(&fs::read(&output).expect("read the served picture"));
    assert!(
        pixels.iter().any(|pixel| pixel[3] > 0),
        "the served picture holds no lettering"
    );

    let preview = server.call(
        "title_overlay",
        json!({"action": "preview", "headline": "SERVED TITLE", "width": 480, "height": 160}),
    );
    assert_eq!(preview["action"], "preview");
    assert!(
        preview["line_count"].as_u64().is_some_and(|lines| lines >= 1),
        "the served preview measured no lettering: {preview}"
    );

    let source = fixture_video(&scratch, "fixture.mp4");
    let burned = server.call(
        "title_overlay",
        json!({
            "action": "burn_video",
            "source": source.display().to_string(),
            "output": scratch.path("served-burned").display().to_string(),
            "headline": "SERVED BURN",
            "mode": "lower_third",
            "start_seconds": 0.0,
            "end_seconds": 1.0,
        }),
    );
    assert_eq!(burned["action"], "burn_video");
    assert_eq!(burned["container"], "mp4");
    assert_eq!(burned["composited_frames"], 10);
    assert!(
        burned["overlay_pixel_difference"].as_f64().is_some_and(|value| value > 0.0),
        "the served burn measured no change: {burned}"
    );
    assert!(scratch.path("served-burned.mp4").is_file());

    let status = server.call("title_overlay", json!({"action": "status"}));
    assert_eq!(status["capabilities"]["external_programs"], false);
    assert!(
        status["capabilities"]["glyph_count"].as_u64().is_some_and(|count| count > 60),
        "the engine reports too few letters: {status}"
    );
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Count the pixels that changed inside and outside the reported boxes.
fn differing_pixels(before: &[u8], after: &[u8], boxes: &Value) -> (usize, usize) {
    let width = 320usize;
    let mut inside = 0usize;
    let mut outside = 0usize;
    for index in 0..before.len() / 3 {
        let changed = (0..3).any(|channel| {
            before[index * 3 + channel].abs_diff(after[index * 3 + channel]) > 24
        });
        if !changed {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let covered = boxes.as_array().is_some_and(|list| {
            list.iter().any(|box_| {
                let left = box_["x"].as_f64().expect("a box x").floor() as usize;
                let top = box_["y"].as_f64().expect("a box y").floor() as usize;
                let right = (box_["x"].as_f64().expect("a box x")
                    + box_["width"].as_f64().expect("a box width"))
                    .ceil() as usize;
                let bottom = (box_["y"].as_f64().expect("a box y")
                    + box_["height"].as_f64().expect("a box height"))
                    .ceil() as usize;
                x >= left && x < right && y >= top && y < bottom
            })
        });
        if covered {
            inside += 1;
        } else {
            outside += 1;
        }
    }
    (inside, outside)
}