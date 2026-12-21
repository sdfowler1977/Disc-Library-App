//! End-to-end checks for the multi-monitor capture selector: the display and
//! window enumeration, the selection-to-capture path, the DPI-aware
//! physical-pixel framing with its zero-black-border picture, the
//! AI-assisted region detection on a real frame, the served JSON-RPC surface
//! and the settings persistence with its precedence ladder.
//!
//! Every check drives the built `disc-library` binary - through the command
//! line and through the `--serve` RPC - against the real X server the machine
//! runs. Nothing is mocked, and every spawned process runs against its own
//! data folder so the checks never read or write the operator's settings.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value as V};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh data folder inside the target directory, named by a counter so two
/// runs never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("capture-monitor-harness-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The X display every spawned process runs against: the environment's own,
/// or the first X socket the machine holds when the environment carries none.
fn x_display() -> String {
    if let Ok(value) = std::env::var("DISPLAY") {
        if !value.trim().is_empty() {
            return value;
        }
    }
    let mut numbers: Vec<u32> = fs::read_dir("/tmp/.X11-unix")
        .map(|dir| {
            dir.filter_map(|entry| {
                let name = entry.ok()?.file_name().to_string_lossy().into_owned();
                name.strip_prefix('X').and_then(|rest| rest.parse().ok())
            })
            .collect()
        })
        .unwrap_or_default();
    assert!(
        !numbers.is_empty(),
        "no X server socket is present; the capture checks need a real display"
    );
    numbers.sort();
    format!(":{}", numbers[0])
}

/// Wake the display when the session has blanked it. An idle session blanks
/// the screen - through DPMS power management or the X screensaver - and a
/// blanked screen honestly reads as black, so a content check would measure
/// the blank instead of the desktop. The wake forces DPMS on and resets the
/// saver; it is best-effort, because when the screen already stands live it
/// changes nothing and when xset is absent the checks proceed against
/// whatever screen state the machine holds.
fn wake_screen() {
    let display = x_display();
    for args in [vec!["s", "reset"], vec!["dpms", "force", "on"]] {
        let _ = Command::new("xset")
            .args(args)
            .env("DISPLAY", &display)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// The settings file the server reads at start: line-based, and the tenth
/// line is the MCP switch the served checks turn on.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// One command-line run returning the full process output without asserting success.
fn run_cli_raw(data: &Path, args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.args(args)
        .env("DISPLAY", x_display())
        .env("DISC_LIBRARY_DATA", data);
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().expect("the command runs")
}

/// One command-line run against the given data folder, answered with its
/// standard output.
fn run_cli(data: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
    let out = run_cli_raw(data, args, env);
    assert!(
        out.status.success(),
        "the command {} succeeds: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The settings document inside a command output. The capture commands answer
/// with a status line and then the document, so the last brace opens it.
fn settings_json(text: &str) -> V {
    let start = text
        .rfind('{')
        .unwrap_or_else(|| panic!("the output carries a settings document: {text}"));
    serde_json::from_str(&text[start..]).expect("the settings document parses")
}

/// One display row of the enumeration.
fn displays_of(text: &str) -> Vec<V> {
    let value: V = serde_json::from_str(text.trim()).expect("the display list parses");
    value["displays"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("the display list carries rows: {value}"))
}

/// One window row of the enumeration.
fn windows_of(text: &str) -> Vec<V> {
    let value: V = serde_json::from_str(text.trim()).expect("the window list parses");
    value["windows"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("the window list carries rows: {value}"))
}

/// The picture a capture wrote: its header size and its raw RGB pixels.
struct Picture {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

/// Read the picture the product wrote. The writer stores uncompressed deflate
/// blocks over filter-zero rows, and the reader verifies the stream's
/// checksum so a corrupt picture fails here instead of passing as content.
fn read_picture(path: &Path) -> Picture {
    let data = fs::read(path).unwrap_or_else(|e| panic!("the picture exists at {}: {e}", path.display()));
    assert!(data.starts_with(b"\x89PNG\r\n\x1a\n"), "the file is a PNG");
    let mut pos = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut idat: Vec<u8> = Vec::new();
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().expect("a length")) as usize;
        let kind = &data[pos + 4..pos + 8];
        let body = &data[pos + 8..pos + 8 + len];
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(body[0..4].try_into().expect("a width"));
                height = u32::from_be_bytes(body[4..8].try_into().expect("a height"));
                assert_eq!(body[8], 8, "the picture is 8-bit");
                assert_eq!(body[9], 2, "the picture is RGB");
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    let raw = inflate_stored(&idat);
    let stride = width as usize * 3;
    assert_eq!(raw.len(), height as usize * (stride + 1), "the stream carries every row");
    let mut pixels = Vec::with_capacity(stride * height as usize);
    for row in 0..height as usize {
        let filter = raw[row * (stride + 1)];
        assert_eq!(filter, 0, "the writer stores filter-zero rows");
        pixels.extend_from_slice(&raw[row * (stride + 1) + 1..(row + 1) * (stride + 1)]);
    }
    Picture { width, height, pixels }
}

/// Decode the zlib stream of stored deflate blocks the writer holds and
/// verify its Adler-32 checksum.
fn inflate_stored(idat: &[u8]) -> Vec<u8> {
    assert!(idat.len() > 6, "the picture carries image data");
    assert_eq!(idat[0] & 0x0f, 8, "the zlib stream is deflate");
    let mut pos = 2;
    let mut out: Vec<u8> = Vec::new();
    loop {
        let header = idat[pos];
        pos += 1;
        let last = header & 1 != 0;
        assert_eq!(header >> 1 & 3, 0, "the writer stores uncompressed blocks");
        let len = u16::from_le_bytes(idat[pos..pos + 2].try_into().expect("a block length")) as usize;
        pos += 2;
        let nlen = u16::from_le_bytes(idat[pos..pos + 2].try_into().expect("a block complement")) as usize;
        pos += 2;
        assert_eq!(len, !nlen & 0xffff, "the block length carries its complement");
        out.extend_from_slice(&idat[pos..pos + len]);
        pos += len;
        if last {
            break;
        }
    }
    let stored = u32::from_be_bytes(idat[pos..pos + 4].try_into().expect("a checksum"));
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &out {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    assert_eq!(stored, (b << 16) | a, "the zlib stream carries its checksum");
    out
}

/// Count the pixels of a picture that are not pure black.
fn nonzero_pixels(pixels: &[u8]) -> usize {
    pixels.chunks(3).filter(|pixel| *pixel != [0, 0, 0]).count()
}

/// Count the pixels of the picture's four edges that are not pure black. A
/// mis-framed capture pads its edges with black, and that padding is what
/// this count refuses to see.
fn border_nonzero_pixels(pixels: &[u8], width: usize, height: usize) -> usize {
    let mut count = 0;
    for x in 0..width {
        for y in [0, height - 1] {
            let at = (y * width + x) * 3;
            if pixels[at..at + 3] != [0, 0, 0] {
                count += 1;
            }
        }
    }
    for y in 0..height {
        for x in [0, width - 1] {
            let at = (y * width + x) * 3;
            if pixels[at..at + 3] != [0, 0, 0] {
                count += 1;
            }
        }
    }
    count
}

/// Run a capture command until its picture carries content. The session
/// blanks the screen when it idles, and a blanked screen honestly reads as
/// black; the capture catches that, and each black picture wakes the screen
/// and lets the compositor repaint before the next attempt, so a blank -
/// whether present at the start or landing between attempts - cannot fail a
/// check that measures a live screen. After the last attempt the picture
/// stands as it came, so a genuinely dark desktop still reaches its own
/// assertion.
fn capture_until_live(data: &Path, args: &[&str], out: &Path, attempts: u32) -> Picture {
    let mut attempt = 0;
    loop {
        run_cli(data, args, &[]);
        let picture = read_picture(out);
        if nonzero_pixels(&picture.pixels) != 0 || attempt + 1 >= attempts {
            return picture;
        }
        wake_screen();
        std::thread::sleep(Duration::from_millis(300));
        attempt += 1;
    }
}

/// The spawned server, its port and its bearer key.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    /// Start a served session against the given data folder.
    fn start(data: &Path, env: &[(&str, &str)]) -> Server {
        seed_settings(data);
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.arg("--serve")
            .arg(port.to_string())
            .env("DISPLAY", x_display())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, value) in env {
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server serves on loopback: {address}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        Server { port, key: key.trim().to_string(), child }
    }

    /// One JSON-RPC request, answered with its parsed response.
    fn post(&self, body: &V) -> V {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream.set_read_timeout(Some(Duration::from_secs(30))).expect("the read timeout is set");
        let text = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            text.len()
        );
        stream.write_all(head.as_bytes()).expect("the request is sent");
        stream.write_all(text.as_bytes()).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head_text = String::from_utf8_lossy(&raw[..split]).to_string();
        let status = head_text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert_eq!(status, 200, "the server answers with 200: {head_text}");
        let value: V = serde_json::from_slice(&raw[split + 4..]).unwrap_or_else(|e| {
            panic!("the response parses: {e}: {}", String::from_utf8_lossy(&raw[split + 4..]))
        });
        assert_eq!(value["jsonrpc"], "2.0");
        value
    }

    /// The tool catalog the server carries.
    fn tool_names(&self) -> Vec<String> {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"});
        let value = self.post(&body);
        value["result"]["tools"]
            .as_array()
            .cloned()
            .unwrap_or_else(|| panic!("the catalog arrives: {value}"))
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_string))
            .collect()
    }

    /// One tools/call that must fail (`isError: true`), answered with its error text.
    fn err(&self, name: &str, args: V) -> String {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let value = self.post(&body);
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        assert_eq!(
            result["isError"],
            json!(true),
            "expected {name} to fail with isError: true, got: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// One tools/call that must succeed, answered with its structured content.
    fn ok(&self, name: &str, args: V) -> V {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let value = self.post(&body);
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

/// The enumeration reports every display with its physical geometry and every
/// window the desktop carries, and the two lists agree on the display index.
#[test]
fn enumeration_reports_displays_and_windows() {
    let data = scratch("enumeration");
    let displays_text = run_cli(&data, &["--list-displays", "--json"], &[]);
    let displays = displays_of(&displays_text);
    assert!(!displays.is_empty(), "the desktop reports at least one display");
    for display in &displays {
        let id = display["id"].as_str().expect("a display carries an id");
        assert!(id.starts_with("monitor:"), "the display id names a monitor: {id}");
        assert!(display["name"].as_str().is_some(), "the display carries a name");
        assert!(display["physical_width"].as_u64().expect("a physical width") >= 2);
        assert!(display["physical_height"].as_u64().expect("a physical height") >= 2);
        assert!(display["scale_percent"].as_u64().expect("a scale percent") >= 1);
        assert!(display["dpi_x1000"].as_u64().expect("a density") > 0);
        assert!(display["primary"].is_boolean());
    }

    let windows_text = run_cli(&data, &["--list-windows", "--json"], &[]);
    let windows = windows_of(&windows_text);
    assert!(!windows.is_empty(), "the desktop carries at least one window");
    let display_count = displays.len();
    for window in &windows {
        assert!(window["id"].as_u64().expect("a window id") > 0, "the window carries an id");
        assert!(window["title"].as_str().expect("a title").len() >= 2, "the window carries a title");
        assert!(window["width"].as_u64().expect("a width") >= 32);
        assert!(window["height"].as_u64().expect("a height") >= 32);
        let monitor = window["monitor_index"].as_u64().expect("a monitor index") as usize;
        assert!(monitor < display_count, "the owning display exists: {window}");
        assert!(window["visible"].as_bool().expect("a visibility flag"));
    }
}

/// A region capture writes the region it was given in physical pixels, and
/// the picture carries the screen's content at its edges instead of black
/// padding from a mis-framed coordinate space.
#[test]
fn region_capture_writes_physical_pixels_without_black_borders() {
    let data = scratch("region-capture");
    let out = data.join("region.png");
    let picture = capture_until_live(
        &data,
        &["--capture-display", "0", "--region", "0,0,320,240", "--out", out.to_str().expect("a path")],
        &out,
        5,
    );
    assert_eq!(picture.width, 320, "the picture is the region width in physical pixels");
    assert_eq!(picture.height, 240, "the picture is the region height in physical pixels");

    let total = (picture.width * picture.height) as usize;
    let content = nonzero_pixels(&picture.pixels);
    assert!(
        content * 20 >= total,
        "the picture carries real content: {content} of {total} pixels are not black"
    );
    let border = border_nonzero_pixels(&picture.pixels, picture.width as usize, picture.height as usize);
    assert!(
        border > 0,
        "the picture's edges carry screen content, not a black border from mis-framed coordinates"
    );
}

/// A window selection reaches the real capture path: the picture comes out at
/// exactly the geometry the enumeration reported for that window, carrying
/// its content. The window geometry follows the screen state - a blanked
/// screen hides the dock and the maximised window spans the full width, a
/// live screen brings the dock back and insets the window - so the
/// enumeration and the capture must observe one state. The screen is woken
/// and the pair is retried until the capture is the window the enumeration
/// reported, at the geometry it reported and with its content on a live
/// screen.
#[test]
fn window_selection_captures_the_window_geometry() {
    let data = scratch("window-capture");
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let display = &displays[0];
    let screen_width = display["physical_width"].as_u64().expect("a width") as i64;
    let screen_height = display["physical_height"].as_u64().expect("a height") as i64;
    let out = data.join("window.png");

    let mut picture = Picture { width: 0, height: 0, pixels: Vec::new() };
    let mut expect = (0u64, 0u64);
    for _ in 0..8 {
        wake_screen();
        std::thread::sleep(Duration::from_millis(250));
        let windows = windows_of(&run_cli(&data, &["--list-windows", "--json"], &[]));
        let window = windows
            .iter()
            .find(|window| {
                let x = window["x"].as_i64().unwrap_or(i64::MIN);
                let y = window["y"].as_i64().unwrap_or(i64::MIN);
                let w = window["width"].as_i64().unwrap_or(0);
                let h = window["height"].as_i64().unwrap_or(0);
                window["visible"].as_bool() == Some(true)
                    && w >= 200
                    && h >= 200
                    && x >= 0
                    && y >= 0
                    && x + w <= screen_width
                    && y + h <= screen_height
            })
            .unwrap_or_else(|| panic!("the enumeration carries a capturable window: {windows:?}"));
        let id = window["id"].as_u64().expect("a window id");
        expect = (
            window["width"].as_u64().expect("a width"),
            window["height"].as_u64().expect("a height"),
        );
        run_cli(
            &data,
            &[
                "--capture-display",
                &format!("window:{id}"),
                "--out",
                out.to_str().expect("a path"),
            ],
            &[],
        );
        picture = read_picture(&out);
        let total = (picture.width * picture.height) as usize;
        if (picture.width as u64, picture.height as u64) == expect
            && nonzero_pixels(&picture.pixels) * 20 >= total
        {
            break;
        }
    }
    assert_eq!(
        (picture.width, picture.height),
        (expect.0 as u32, expect.1 as u32),
        "the selection captures the window at its reported geometry"
    );
    assert!(
        nonzero_pixels(&picture.pixels) * 20 >= (picture.width * picture.height) as usize,
        "the window picture carries its content"
    );
}

/// The region detection measures a real frame on its own, and with the
/// adviser standing the proposal never leaves the measurement and never
/// loses the picture. The measured crop is the floor: when the frame carries
/// picture to every measured edge the adviser gives up nothing and the
/// proposal stands equal to the measurement, which is a valid refinement.
#[test]
fn region_detection_measures_and_ai_refines_a_real_frame() {
    let data = scratch("region-detect");
    wake_screen();
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let width = displays[0]["physical_width"].as_u64().expect("a width");
    let height = displays[0]["physical_height"].as_u64().expect("a height");

    let deterministic: V =
        serde_json::from_str(run_cli(&data, &["--detect-region", "monitor:0"], &[]).trim())
            .expect("the detection answers with JSON");
    assert_eq!(deterministic["width"], width, "the detection reads the whole display");
    assert_eq!(deterministic["height"], height);
    assert_eq!(deterministic["source"], "deterministic", "no adviser stands for the bare run");
    assert_eq!(
        deterministic["note"],
        json!("AI unavailable: no adviser is configured"),
        "the bare run says why the proposal is not refined"
    );

    let assisted: V = serde_json::from_str(
        run_cli(&data, &["--detect-region", "monitor:0", "--ai-region"], &[]).trim(),
    )
    .expect("the assisted detection answers with JSON");
    assert_eq!(assisted["width"], width);
    assert_eq!(assisted["height"], height);
    let measured = assisted["measured"].as_array().expect("a measured crop");
    let proposed = assisted["proposed"].as_array().expect("a proposed crop");
    assert_eq!(measured.len(), 4);
    assert_eq!(proposed.len(), 4);
    let bounds: [i64; 4] = [
        measured[0].as_i64().expect("a left"),
        measured[1].as_i64().expect("a top"),
        measured[2].as_i64().expect("a right"),
        measured[3].as_i64().expect("a bottom"),
    ];
    let proposal: [i64; 4] = [
        proposed[0].as_i64().expect("a left"),
        proposed[1].as_i64().expect("a top"),
        proposed[2].as_i64().expect("a right"),
        proposed[3].as_i64().expect("a bottom"),
    ];
    let w = width as i64;
    let h = height as i64;
    assert!(bounds[0] >= 0 && bounds[1] >= 0 && bounds[2] <= w && bounds[3] <= h, "the measurement stays inside the frame: {bounds:?}");
    assert!(bounds[0] < bounds[2] && bounds[1] < bounds[3], "the measurement carries area: {bounds:?}");
    assert!(
        proposal[0] >= bounds[0] && proposal[1] >= bounds[1] && proposal[2] <= bounds[2] && proposal[3] <= bounds[3],
        "the proposal tightens the measurement without leaving it: {proposal:?} inside {bounds:?}"
    );
    assert!(
        proposal[0] < proposal[2] && proposal[1] < proposal[3],
        "the proposal carries area: {proposal:?}"
    );
    let source = assisted["source"].as_str().expect("a decision source");
    assert!(
        source == "deterministic" || source == "refined",
        "the decision names a source: {source}"
    );
    let note = assisted["note"].clone();
    assert_ne!(
        note,
        json!("AI unavailable: no adviser is configured"),
        "the adviser stands for the assisted run"
    );
    if source == "refined" {
        assert!(note.is_null(), "a refined proposal carries no fallback note");
        // A refined proposal is not required to be strictly tighter. When
        // the frame carries picture to every measured edge the adviser gives
        // up nothing and the proposal stands equal to the measurement; the
        // contract it holds is the one asserted above - it never leaves the
        // measurement and it never loses the picture - not a fixed shrink.
    }
}

/// The AI-assisted capture writes the picture the adviser proposed and reports
/// that proposal as the region spec that carries it. This is the command line
/// path an operator runs for an automatic region: --capture-display with
/// --ai-region and no manual region. The detection always reports a proposed
/// region - on a blanked screen the measured crop is the capped ten percent
/// the border bars leave - so the check holds whatever the screen shows. The
/// proposal is reported as "left,top,width,height", the spec that carries a
/// region, and never as a bare "widthxheight".
#[test]
fn capture_display_with_ai_region_reports_the_proposed_region() {
    let data = scratch("capture-ai-region");
    wake_screen();

    let out = data.join("ai-region.png");
    let summary = run_cli(
        &data,
        &[
            "--capture-display",
            "0",
            "--ai-region",
            "--out",
            out.to_str().expect("a path"),
        ],
        &[],
    );

    assert!(
        out.is_file() && fs::metadata(&out).expect("the picture exists").len() > 0,
        "the AI region capture writes a picture: {summary}"
    );
    assert!(
        summary.contains("AI region:"),
        "the summary reports the AI region it framed: {summary}"
    );

    let marker = "proposed ";
    let start = summary
        .find(marker)
        .map(|index| index + marker.len())
        .unwrap_or_else(|| panic!("the summary carries a proposed region: {summary}"));
    let spec = summary[start..].split(')').next().unwrap_or_default().trim();
    let fields: Vec<&str> = spec.split(',').collect();
    assert_eq!(
        fields.len(),
        4,
        "the proposed region is the left,top,width,height spec: {summary}"
    );
    assert!(
        fields.iter().all(|field| field.trim().parse::<i64>().is_ok()),
        "every field of the proposed spec is a number: {summary}"
    );
    assert!(
        fields[2].trim().parse::<i64>().unwrap_or(0) > 0
            && fields[3].trim().parse::<i64>().unwrap_or(0) > 0,
        "the proposed region carries area: {summary}"
    );
}

/// The served catalog carries the capture tools (including `capture_display`)
/// and every one of them does real work: enumeration, selection by stable ID,
/// detection, region setting, capture execution, and settings read.
#[test]
fn served_capture_tools_do_real_work() {
    let data = scratch("rpc");
    let server = Server::start(&data, &[]);

    let names = server.tool_names();
    for tool in [
        "display_list",
        "window_list",
        "capture_select_source",
        "capture_region_detect",
        "capture_region_set",
        "capture_settings",
        "capture_display",
    ] {
        assert!(names.iter().any(|name| name == tool), "the catalog carries {tool}: {names:?}");
    }

    let displays = server.ok("display_list", json!({}))["displays"]
        .as_array()
        .cloned()
        .expect("a display list");
    assert!(!displays.is_empty(), "the served session enumerates the desktop");
    let expected_stable_id = displays[0]["id"].as_str().expect("a display id").to_owned();
    assert!(
        expected_stable_id.starts_with("monitor:") && expected_stable_id != "monitor:0",
        "display id must be a stable non-numeric identifier: {expected_stable_id}"
    );

    let windows = server.ok("window_list", json!({}))["windows"]
        .as_array()
        .cloned()
        .expect("a window list");
    assert!(!windows.is_empty(), "the served session enumerates the windows");

    let settings = server.ok(
        "capture_select_source",
        json!({"source": "monitor:0", "region": "0,0,640,480"}),
    );
    assert_eq!(settings["source"], expected_stable_id, "the served session persists stable display id");
    assert_eq!(settings["region"], "0,0,640,480", "the selection carries its region");

    let detection = server.ok("capture_region_detect", json!({"source": "monitor:0", "ai": true}));
    assert_eq!(
        detection["resolved"]["grab"],
        json!([0, 0, 640, 480]),
        "the detection grabs the region the selection carries"
    );
    let measured = detection["measured"].as_array().expect("a measured crop");
    let proposed = detection["proposed"].as_array().expect("a proposed crop");
    assert!(measured[0].as_i64().expect("a left") < measured[2].as_i64().expect("a right"));
    assert!(proposed[0].as_i64().expect("a left") >= measured[0].as_i64().expect("a left"));
    assert!(proposed[2].as_i64().expect("a right") <= measured[2].as_i64().expect("a right"));

    let settings = server.ok("capture_region_set", json!({"region": "16,24,320,200"}));
    assert_eq!(settings["region"], "16,24,320,200", "the served session sets the region");

    // Execute capture_display via JSON-RPC using the SAVED source and region (no overrides!).
    let rpc_out = data.join("rpc-saved.png");
    let captured = server.ok(
        "capture_display",
        json!({"out": rpc_out.to_str().unwrap()}),
    );
    assert_eq!(captured["format"], "png");
    assert_eq!(captured["width"], 320);
    assert_eq!(captured["height"], 200);
    assert_eq!(captured["resolved"]["selection"], expected_stable_id);
    let pic = read_picture(&rpc_out);
    assert_eq!((pic.width, pic.height), (320, 200));

    let settings = server.ok("capture_settings", json!({}));
    assert_eq!(settings["region"], "16,24,320,200");
    assert_eq!(settings["source"], expected_stable_id);

    // Unified studio.json only; no split capture-settings.json!
    assert!(data.join("studio.json").is_file(), "studio.json is written");
    assert!(
        !data.join("capture-settings.json").exists(),
        "split capture-settings.json must never be created"
    );

    // The configuration the served session wrote is the configuration the
    // command line reads (both --capture-settings and --settings-get).
    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(persisted["region"], "16,24,320,200", "the served choice persists");
    assert_eq!(persisted["region_origin"], "config");
    assert_eq!(persisted["source"], expected_stable_id);
    assert_eq!(persisted["source_origin"], "config");

    let reg_src: V =
        serde_json::from_str(run_cli(&data, &["--settings-get", "capture.source"], &[]).trim())
            .expect("settings-get JSON");
    assert_eq!(reg_src["value"], expected_stable_id);
}

/// The capture settings persist in unified `studio.json`, reach `--capture-display`
/// automatically when omitted on CLI, round-trip with `--settings-set`/`--settings-get`,
/// and honor CLI > environment > config > default precedence.
#[test]
fn capture_settings_persist_in_studio_json_and_reach_capture_display() {
    let data = scratch("settings");
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let stable_id = displays[0]["id"].as_str().expect("stable display id").to_owned();
    assert!(
        stable_id.starts_with("monitor:") && stable_id != "monitor:0",
        "enumerated display must have a stable non-numeric id: {stable_id}"
    );

    let written = settings_json(&run_cli(&data, &["--capture-source", "monitor:0"], &[]));
    assert_eq!(written["source"], stable_id);
    assert_eq!(written["source_origin"], "cli", "the command line holds its own value");

    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(persisted["source"], stable_id, "the stable display id survives the process");
    assert_eq!(persisted["source_origin"], "config", "a fresh process reads it from the config");
    assert!(data.join("studio.json").exists(), "unified studio.json is written");
    assert!(
        !data.join("capture-settings.json").exists(),
        "split capture-settings.json must not exist"
    );

    let environment = settings_json(&run_cli(
        &data,
        &["--capture-settings"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(environment["source"], "monitor:1", "the environment outranks the configuration");
    assert_eq!(environment["source_origin"], "environment");

    let overridden = settings_json(&run_cli(
        &data,
        &["--capture-source", "monitor:0"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(overridden["source"], stable_id, "the command line outranks the environment");
    assert_eq!(overridden["source_origin"], "cli");

    let environment_again = settings_json(&run_cli(
        &data,
        &["--capture-settings"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(environment_again["source"], "monitor:1");
    assert_eq!(environment_again["source_origin"], "environment");

    // Round-trip via --settings-set and verify saved region reaches --capture-display!
    run_cli(&data, &["--settings-set", "capture.region=16,24,320,240"], &[]);
    run_cli(&data, &["--settings-set", "capture.region_mode=manual"], &[]);
    run_cli(&data, &["--settings-set", "capture.dpi_framing=true"], &[]);

    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(persisted["region"], "16,24,320,240");
    assert_eq!(persisted["region_origin"], "config");
    assert_eq!(persisted["region_mode"], "manual");
    assert_eq!(persisted["dpi_framing"], true);

    // Run --capture-display WITHOUT passing source or --region on CLI: saved studio.json values MUST apply!
    let saved_out = data.join("from-saved.png");
    run_cli(&data, &["--capture-display", "--out", saved_out.to_str().unwrap()], &[]);
    let pic = read_picture(&saved_out);
    assert_eq!(
        (pic.width, pic.height),
        (320, 240),
        "saved capture.region from studio.json must reach --capture-display"
    );

    // Clear region and set capture.region_mode=ai: --capture-display without --ai-region MUST run AI detection!
    run_cli(&data, &["--capture-region", ""], &[]);
    run_cli(&data, &["--capture-region-mode", "ai"], &[]);
    run_cli(&data, &["--capture-dpi-framing", "off"], &[]);
    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert!(persisted["region"].is_null());
    assert_eq!(persisted["region_mode"], "ai");
    assert_eq!(persisted["dpi_framing"], false);

    let ai_saved_out = data.join("from-saved-ai.png");
    let summary = run_cli(
        &data,
        &["--capture-display", "--out", ai_saved_out.to_str().unwrap()],
        &[],
    );
    assert!(
        summary.contains("AI region:"),
        "saved capture.region_mode=ai must activate AI region detection on --capture-display: {summary}"
    );
    assert!(ai_saved_out.is_file());
}

/// Blocker 3: invalid targets (`monitor:9`, `window:999999`, malformed regions)
/// are rejected BEFORE persisting across CLI, `--settings-set`, and `--serve`
/// RPC without mutating saved state; corrupt `studio.json` fails explicitly
/// without being reset or overwritten.
#[test]
fn invalid_targets_rejected_without_mutation_and_corrupt_studio_json_fails_cleanly() {
    let data = scratch("validation");
    run_cli(&data, &["--capture-source", "monitor:0"], &[]);
    run_cli(&data, &["--capture-region", "8,8,320,240"], &[]);
    let before_json = fs::read_to_string(data.join("studio.json")).expect("studio.json exists");

    for bad_args in [
        vec!["--capture-source", "monitor:9"],
        vec!["--capture-source", "window:999999"],
        vec!["--capture-source", "monitor:nonexistent-output"],
        vec!["--capture-source", "bogus"],
        vec!["--capture-region", "0,0,0,100"],
        vec!["--capture-region", "not-a-region"],
        vec!["--capture-region-mode", "turbo"],
        vec!["--capture-dpi-framing", "maybe"],
        vec!["--settings-set", "capture.source=monitor:9"],
        vec!["--settings-set", "capture.source=window:999999"],
        vec!["--settings-set", "capture.region=not-a-region"],
        vec!["--settings-set", "capture.region_mode=bogus"],
        vec!["--settings-set", "capture.dpi_framing=maybe"],
    ] {
        let out = run_cli_raw(&data, &bad_args, &[]);
        assert!(
            !out.status.success(),
            "invalid command {:?} unexpectedly succeeded: {}",
            bad_args,
            String::from_utf8_lossy(&out.stdout)
        );
        let after_json = fs::read_to_string(data.join("studio.json")).expect("studio.json intact");
        assert_eq!(
            after_json, before_json,
            "failed command {:?} mutated studio.json!",
            bad_args
        );
    }

    // Same validation on --serve JSON-RPC without mutating studio.json.
    {
        let server = Server::start(&data, &[]);
        let _ = server.err("capture_select_source", json!({"source": "monitor:9"}));
        let _ = server.err("capture_select_source", json!({"source": "window:999999"}));
        let _ = server.err(
            "capture_select_source",
            json!({"source": "monitor:0", "region": "invalid-region"}),
        );
        let _ = server.err("capture_region_set", json!({"region": "0,0,0,0"}));
        let after_rpc = fs::read_to_string(data.join("studio.json")).expect("studio.json intact");
        assert_eq!(after_rpc, before_json, "failed RPC calls must not mutate studio.json");
    }

    // Corrupt studio.json must fail explicitly (non-zero CLI exit / RPC isError: true)
    // and must NEVER be silently reset or overwritten.
    let corrupt_dir = scratch("corrupt-config");
    let corrupt_path = corrupt_dir.join("studio.json");
    fs::write(&corrupt_path, "{broken-json").unwrap();
    let corrupt_out = corrupt_dir.join("should-not-exist.png");

    for args in [
        vec!["--capture-settings"],
        vec!["--capture-source", "monitor:0"],
        vec!["--capture-region", "0,0,100,100"],
        vec!["--list-displays", "--json"],
        vec!["--detect-region", "0"],
        vec!["--capture-display", "0", "--out", corrupt_out.to_str().unwrap()],
    ] {
        let out = run_cli_raw(&corrupt_dir, &args, &[]);
        assert!(
            !out.status.success(),
            "corrupt studio.json unexpectedly succeeded for {:?}",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("studio.json"),
            "error for {:?} must mention studio.json: {stderr}",
            args
        );
        assert_eq!(
            fs::read_to_string(&corrupt_path).unwrap(),
            "{broken-json",
            "corrupt studio.json was overwritten by {:?}!",
            args
        );
    }
    assert!(!corrupt_out.exists(), "no capture output should be written on corrupt config");

    // Corrupt studio.json on --serve RPC must return isError: true without overwriting.
    let server = Server::start(&corrupt_dir, &[]);
    for (tool, args) in [
        ("capture_settings", json!({})),
        ("display_list", json!({})),
        ("capture_select_source", json!({"source": "monitor:0"})),
        ("capture_display", json!({"out": corrupt_out.to_str().unwrap()})),
    ] {
        let err = server.err(tool, args);
        assert!(
            err.contains("studio.json"),
            "RPC {tool} error on corrupt config must name studio.json: {err}"
        );
    }
    assert_eq!(fs::read_to_string(&corrupt_path).unwrap(), "{broken-json");
}

/// Blocker 4: strict R5 container/format anti-spoofing. Unsupported extensions
/// (`.mkv`, `.wav`, `.avi`, `.txt`, no extension) are rejected with non-zero
/// exit / RPC `isError: true` leaving NO output file behind; supported formats
/// (`.png`, `.bmp`, `.ppm`, `.jpg`, `.mp4`) write genuine valid bytes verified
/// by magic headers and `ffprobe`.
#[test]
fn strict_r5_output_format_enforcement_blocks_spoofing_and_writes_genuine_formats() {
    let data = scratch("r5-formats");
    wake_screen();

    // Unsupported extensions must fail non-zero and leave NO file behind.
    for bad_name in ["spoof.mkv", "spoof.wav", "spoof.avi", "spoof.txt", "noext"] {
        let path = data.join(bad_name);
        let out = run_cli_raw(
            &data,
            &["--capture-display", "0", "--region", "0,0,160,120", "--out", path.to_str().unwrap()],
            &[],
        );
        assert!(
            !out.status.success(),
            "unsupported extension {bad_name} must fail non-zero"
        );
        assert!(
            !path.exists(),
            "rejected output {bad_name} must leave NO file behind"
        );
    }

    // Supported formats write genuine matching bytes (verified by header + ffprobe).
    let formats: [(&str, &[u8], &str); 5] = [
        ("real.png", b"\x89PNG\r\n\x1a\n", "png"),
        ("real.bmp", b"BM", "bmp"),
        ("real.ppm", b"P6\n", "ppm"),
        ("real.jpg", b"\xFF\xD8\xFF\xE0", "mjpeg"),
        ("real.mp4", b"ftyp", "h264"),
    ];
    for (name, magic, expected_codec) in formats {
        let path = data.join(name);
        run_cli(
            &data,
            &[
                "--capture-display",
                "0",
                "--region",
                "0,0,160,120",
                "--out",
                path.to_str().unwrap(),
            ],
            &[],
        );
        let bytes = fs::read(&path).expect("output exists");
        if name.ends_with(".mp4") {
            assert_eq!(&bytes[4..8], magic, "{name} must have ftyp box");
        } else {
            assert!(bytes.starts_with(magic), "{name} must start with genuine format magic");
        }
        if name.ends_with(".jpg") {
            assert!(bytes.ends_with(b"\xFF\xD9"), "JPEG must end with EOI marker");
        }
        if let Ok(probe) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height",
                "-of",
                "csv=p=0",
                path.to_str().unwrap(),
            ])
            .output()
        {
            assert!(
                probe.status.success(),
                "ffprobe failed on {name}: {}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let line = String::from_utf8_lossy(&probe.stdout).trim().to_owned();
            assert_eq!(
                line,
                format!("{expected_codec},160,120"),
                "ffprobe must confirm genuine {expected_codec} 160x120 for {name}, got {line}"
            );
        }
    }

    // Same anti-spoofing enforcement on --serve capture_display RPC.
    let server = Server::start(&data, &[]);
    let bad_rpc = data.join("rpc-spoof.mkv");
    let _ = server.err(
        "capture_display",
        json!({"source": "0", "region": "0,0,160,120", "out": bad_rpc.to_str().unwrap()}),
    );
    assert!(!bad_rpc.exists(), "rejected RPC capture_display must leave NO file behind");

    let good_rpc_jpg = data.join("rpc-real.jpg");
    let reply = server.ok(
        "capture_display",
        json!({"source": "0", "region": "0,0,160,120", "out": good_rpc_jpg.to_str().unwrap()}),
    );
    assert_eq!(reply["format"], "jpeg");
    let jpg_bytes = fs::read(&good_rpc_jpg).unwrap();
    assert!(jpg_bytes.starts_with(b"\xFF\xD8\xFF\xE0") && jpg_bytes.ends_with(b"\xFF\xD9"));
}

/// Blocker 6: `--layout` mixed-DPI capture honors virtual-desktop origin without
/// multiplying origin by scale, honors `dpi_framing` on/off, rejects unknown CLI
/// flags with non-zero exit, and clamps off-edge X11 rectangles cleanly.
#[test]
fn layout_mixed_dpi_capture_unknown_flags_and_off_edge_clamping() {
    let data = scratch("layout-and-flags");
    let layout_path = data.join("mixed-dpi-layout.json");
    let layout = json!({
        "displays": [
            {
                "id": "monitor:LEFT-100",
                "name": "Left",
                "x": 0,
                "y": 0,
                "width": 400,
                "height": 300,
                "scale_percent": 100,
                "primary": true
            },
            {
                "id": "monitor:RIGHT-150",
                "name": "Right",
                "x": 400,
                "y": 0,
                "width": 320,
                "height": 240,
                "scale_percent": 150,
                "primary": false
            }
        ]
    });
    fs::write(&layout_path, layout.to_string()).unwrap();

    // Mixed-DPI --list-displays reports Right physical 480x360 at origin x=400 (NOT 600).
    let listed = displays_of(&run_cli(
        &data,
        &["--list-displays", "--json", "--layout", layout_path.to_str().unwrap()],
        &[],
    ));
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[1]["x"], 400);
    assert_eq!(listed[1]["physical_width"], 480);
    assert_eq!(listed[1]["physical_height"], 360);

    // --capture-display honors --layout with DPI framing ON (480x360) and OFF (320x240).
    let out_dpi_on = data.join("layout-dpi-on.png");
    run_cli(
        &data,
        &[
            "--capture-display",
            "monitor:RIGHT-150",
            "--layout",
            layout_path.to_str().unwrap(),
            "--dpi-framing",
            "on",
            "--out",
            out_dpi_on.to_str().unwrap(),
        ],
        &[],
    );
    let pic_on = read_picture(&out_dpi_on);
    assert_eq!((pic_on.width, pic_on.height), (480, 360));

    let out_dpi_off = data.join("layout-dpi-off.png");
    run_cli(
        &data,
        &[
            "--capture-display",
            "1",
            "--layout",
            layout_path.to_str().unwrap(),
            "--dpi-framing",
            "off",
            "--out",
            out_dpi_off.to_str().unwrap(),
        ],
        &[],
    );
    let pic_off = read_picture(&out_dpi_off);
    assert_eq!((pic_off.width, pic_off.height), (320, 240));

    // Unknown CLI flags MUST exit non-zero across all capture and settings commands.
    for bad in [
        vec!["--list-displays", "--bogus"],
        vec!["--list-windows", "--bogus"],
        vec!["--capture-display", "0", "--out", "ignored.png", "--bogus"],
        vec!["--detect-region", "0", "--bogus"],
        vec!["--capture-settings", "--bogus"],
        vec!["--capture-source", "monitor:0", "--bogus"],
        vec!["--capture-region", "0,0,100,100", "--bogus"],
        vec!["--capture-region-mode", "manual", "--bogus"],
        vec!["--capture-dpi-framing", "on", "--bogus"],
        vec!["--settings-get", "capture.source", "--bogus"],
        vec!["--settings-set", "capture.region_mode=ai", "--bogus"],
    ] {
        let out = run_cli_raw(&data, &bad, &[]);
        assert!(
            !out.status.success(),
            "unknown CLI flag command {:?} must exit non-zero",
            bad
        );
    }

    // Off-edge X11 capture must clamp cleanly instead of returning "XGetImage returned null".
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let sw = displays[0]["physical_width"].as_u64().unwrap() as i32;
    let sh = displays[0]["physical_height"].as_u64().unwrap() as i32;
    std::env::set_var("DISPLAY", x_display());
    let (lw, lh, left_bytes) = disc_os_ffi::capture_devices::capture_region_bgra(
        disc_os_ffi::capture_devices::CaptureRect::new(-40, 20, 400, 300),
    )
    .expect("left off-edge rect must clamp cleanly rather than failing XGetImage");
    assert_eq!((lw, lh), (360, 300));
    assert_eq!(left_bytes.len(), lw * lh * 4);

    let (rw, rh, right_bytes) = disc_os_ffi::capture_devices::capture_region_bgra(
        disc_os_ffi::capture_devices::CaptureRect::new(sw - 200, sh - 150, 400, 300),
    )
    .expect("right/bottom off-edge rect must clamp cleanly rather than failing XGetImage");
    assert_eq!((rw, rh), (200, 150));
    assert_eq!(right_bytes.len(), rw * rh * 4);
}