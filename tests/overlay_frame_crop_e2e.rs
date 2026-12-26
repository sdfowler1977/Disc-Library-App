//! End-to-end verification of overlay removal and frame crop.
//!
//! Exercises the shipped binary across CLI, `--serve` MCP (direct arguments,
//! `input` object, `input` text, and direct JSON-RPC methods), runtime settings
//! (`--settings-set`, MCP `settings_set`, dotted `settings.set`, and
//! `settings_registry::rpc_dispatch`), real frame and container inputs/outputs
//! (MP4, MOV, MKV, PNG, PPM), strict schema enforcement, duplicate CLI flag
//! refusals, anti-spoofing with zero bytes written on refusal, and the
//! Operations widget canonical digest.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::var_os("DISC_LIBRARY_DATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("disc-library-overlay-framecrop"));
        let path = root.join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create scratch directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(data: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("run disc-library binary")
}

fn cli_ok(data: &Path, args: &[&str]) -> V {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "{args:?} failed (status={:?}): stderr={} stdout={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "{args:?} answered invalid JSON: {e}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_fail(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "{args:?} must fail, stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(output.status.code(), Some(1), "{args:?} must exit 1");
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn read_bytes_opt(path: &Path) -> Option<Vec<u8>> {
    fs::read(path).ok()
}

fn write_ppm(path: &Path, width: usize, height: usize, rgb: &[u8]) {
    assert_eq!(rgb.len(), width * height * 3);
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(rgb);
    fs::write(path, bytes).expect("write PPM");
}

fn read_ppm(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).expect("read PPM");
    let text = String::from_utf8_lossy(&bytes);
    let mut lines = text.split('\n');
    assert_eq!(lines.next(), Some("P6"), "binary P6 PPM header");
    let dims: Vec<usize> = lines
        .next()
        .expect("dimensions line")
        .split_whitespace()
        .map(|part| part.parse().expect("numeric dimensions"))
        .collect();
    assert_eq!(dims.len(), 2);
    assert_eq!(lines.next(), Some("255"));
    let header = format!("P6\n{} {}\n255\n", dims[0], dims[1]);
    let pixels = bytes[header.len()..].to_vec();
    (dims[0], dims[1], pixels)
}

/// Six 64x48 frames whose background changes every frame, with a static
/// 12x12 logo in the top-left corner at luma 128.
fn write_logo_clip(dir: &Path) -> Vec<PathBuf> {
    write_logo_clip_box(dir, "logo", 4..16, 4..16)
}

/// Six 64x48 frames with a static corner logo spanning `xs` x `ys`.
fn write_logo_clip_box(
    dir: &Path,
    prefix: &str,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
) -> Vec<PathBuf> {
    let width = 64usize;
    let height = 48usize;
    let mut paths = Vec::new();
    for frame in 0..6usize {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                let v = if xs.contains(&x) && ys.contains(&y) {
                    128u8
                } else {
                    let phase = 2.0
                        * std::f32::consts::PI
                        * ((x + y) as f32 / 64.0 - frame as f32 / 6.0);
                    (128.0 + 100.0 * phase.sin()).round().clamp(0.0, 255.0) as u8
                };
                rgb.extend_from_slice(&[v, v, v]);
            }
        }
        let path = dir.join(format!("{prefix}-{frame}.ppm"));
        write_ppm(&path, width, height, &rgb);
        paths.push(path);
    }
    paths
}

/// A 64x48 picture with coloured content and black bars on the named sides.
fn bar_picture(
    dir: &Path,
    name: &str,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
) -> PathBuf {
    let width = 64usize;
    let height = 48usize;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let black = y < top || y >= height - bottom || x < left || x >= width - right;
            if black {
                rgb.extend_from_slice(&[0, 0, 0]);
            } else {
                rgb.extend_from_slice(&[
                    ((x * 3) % 253 + 1) as u8,
                    ((y * 4) % 251 + 2) as u8,
                    ((x + y) % 249 + 3) as u8,
                ]);
            }
        }
    }
    let path = dir.join(name);
    write_ppm(&path, width, height, &rgb);
    path
}

fn assert_mp4_or_mov(path: &Path, brand: &[u8; 4]) {
    let bytes = fs::read(path).expect("container file exists");
    assert!(bytes.len() > 64, "container carries a real payload");
    assert_eq!(&bytes[4..8], b"ftyp", "file starts with an ftyp box");
    assert_eq!(&bytes[8..12], brand, "brand names the requested container");
    let needle = b"avc1";
    assert!(
        bytes.windows(needle.len()).any(|window| window == needle),
        "container carries a real AVC track"
    );
}

fn assert_mkv(path: &Path) {
    let bytes = fs::read(path).expect("Matroska file exists");
    assert!(bytes.len() > 32);
    assert_eq!(&bytes[..4], &[0x1a, 0x45, 0xdf, 0xa3], "EBML header");
}

fn assert_png_size(path: &Path, width: u32, height: u32) {
    let bytes = fs::read(path).expect("PNG file exists");
    assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((w, h), (width, height), "PNG carries expected dimensions");
}

fn frame_strings(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().map(|p| p.display().to_string()).collect()
}

fn frames_json(paths: &[PathBuf]) -> String {
    json!({ "frames": frame_strings(paths) }).to_string()
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind loopback port 0")
        .local_addr()
        .expect("read loopback port")
        .port()
}

struct Harness {
    port: u16,
    key: String,
    child: Child,
}

impl Harness {
    fn start(data: &Path) -> Harness {
        fs::create_dir_all(data).unwrap();
        if !data.join("settings").exists() {
            fs::write(
                data.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .unwrap();
        }
        if !data.join("studio.json").exists() {
            fs::write(data.join("studio.json"), json!({"overrides": {}}).to_string()).unwrap();
        }
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read server address");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let _ = child.kill();
            let _ = child.wait();
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("server failed to start on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("bearer key exists once server starts")
            .trim()
            .to_string();
        let harness = Harness { port, key, child };
        harness.initialize();
        harness
    }

    fn post(&self, body: &V) -> V {
        let raw = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("connect to --serve");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            raw.len()
        );
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("complete HTTP response");
        let text = String::from_utf8_lossy(&response[split + 4..]);
        if text.trim().is_empty() {
            return V::Null;
        }
        serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("response parses as JSON: {e}: {text}"))
    }

    fn initialize(&self) {
        let init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "clientInfo": {"name": "overlay-framecrop-harness", "version": "1.0"},
                "capabilities": {}
            }
        });
        let response = self.post(&init);
        assert!(response.get("result").is_some(), "initialize answers: {response}");
        self.post(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    fn tools(&self) -> Vec<V> {
        let response = self.post(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
        response["result"]["tools"]
            .as_array()
            .expect("tools/list returns array")
            .clone()
    }

    fn call(&self, name: &str, args: V) -> V {
        let response = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        }));
        response["result"].clone()
    }

    fn ok(&self, name: &str, args: V) -> V {
        let result = self.call(name, args);
        assert_ne!(
            result["isError"],
            json!(true),
            "{name} call succeeded: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, args: V) -> String {
        let result = self.call(name, args);
        assert_eq!(
            result["isError"],
            json!(true),
            "{name} call must fail, got: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    fn rpc_method(&self, method: &str, params: V) -> V {
        self.post(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": method,
            "params": params
        }))
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn overlay_detects_static_logo_with_runtime_settings_and_removes_it() {
    let dir = ScratchDir::new("overlay-detect");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);

    let report = cli_ok(&data, &["--overlay-removal", &frames_json(&frames)]);
    assert_eq!(report["operation"], "overlay_removal");
    assert_eq!(report["action"], "detect");
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 48);
    let regions = report["regions"].as_array().expect("regions are listed");
    assert!(!regions.is_empty(), "static corner logo is detected");
    let region = &regions[0];
    assert_eq!(region["kind"], "bug");
    let bounds = &region["bounds"];
    assert!(bounds["x0"].as_u64().unwrap() <= 4);
    assert!(bounds["y0"].as_u64().unwrap() <= 4);
    assert!(bounds["x1"].as_u64().unwrap() >= 15);
    assert!(bounds["y1"].as_u64().unwrap() >= 15);

    // Profile selection actually takes effect (tape_restoration raises default
    // min_region_area from 48 to 96, hiding an 8x8 = 64 px logo unless overridden).
    let small_logo = write_logo_clip_box(dir.path(), "small", 4..12, 4..12);
    let small_list = frame_strings(&small_logo);
    let screen_found = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "detect",
            &json!({"frames": small_list, "profile": "screen_capture"}).to_string(),
        ],
    );
    assert!(screen_found["region_count"].as_u64().unwrap() >= 1);
    let tape_hidden = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "detect",
            &json!({"frames": small_list, "profile": "tape_restoration"}).to_string(),
        ],
    );
    assert_eq!(
        tape_hidden["region_count"], 0,
        "tape_restoration must keep its 96 px default min_region_area rather than being overwritten by screen_capture built-ins"
    );

    // Saved setting is read at run time; explicit request field wins.
    cli_ok(&data, &["--settings-set", "overlay.min_region_area=1000"]);
    let hidden = cli_ok(&data, &["--overlay-removal", &frames_json(&frames)]);
    assert_eq!(hidden["region_count"], 0, "saved minimum hides logo");
    let shown = cli_ok(
        &data,
        &[
            "--overlay-removal",
            &json!({ "frames": list, "min_region_area": 48 }).to_string(),
        ],
    );
    assert!(shown["region_count"].as_u64().unwrap() >= 1, "explicit request wins");

    // Remove the overlay to a real MP4 container.
    let output = dir.path().join("cleaned.mp4");
    let removed = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": output.display().to_string(),
                "min_region_area": 48,
                "profile": "tape_restoration",
            })
            .to_string(),
        ],
    );
    assert_eq!(removed["action"], "remove");
    assert_eq!(removed["format"], "mp4");
    assert_eq!(removed["width"], 64);
    assert_eq!(removed["height"], 48);
    assert_eq!(removed["frames"], 6);
    assert!(removed["bytes"].as_u64().unwrap() > 64);
    assert!(removed["reconstructed_pixels"].as_u64().unwrap() > 0);
    assert_mp4_or_mov(&output, b"isom");

    // Container reads back with every frame intact.
    let back = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": output.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(back["frames"], 6);
    assert_eq!(back["width"], 64);
    assert_eq!(back["height"], 48);

    // overlay_removal reads the real MP4 container back and finds no logo.
    let rechecked = cli_ok(
        &data,
        &[
            "--overlay-removal",
            &json!({
                "source": output.display().to_string(),
                "min_region_area": 48,
            })
            .to_string(),
        ],
    );
    assert_eq!(rechecked["frames"], 6);
    assert_eq!(rechecked["width"], 64);
    assert_eq!(rechecked["height"], 48);
    assert_eq!(rechecked["region_count"], 0, "logo is gone from encoded frames");

    // Frame-writer output is a genuine PPM with the logo filled in.
    let ppm = dir.path().join("cleaned.ppm");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": ppm.display().to_string(),
                "min_region_area": 48,
            })
            .to_string(),
        ],
    );
    let (w, h, pixels) = read_ppm(&ppm);
    assert_eq!((w, h), (64, 48));
    let logo_pixel = (8 * w + 8) * 3;
    assert_ne!(
        pixels[logo_pixel], 128,
        "static logo pixel is reconstructed from its neighbourhood"
    );

    // Unknown profile refused before anything is written.
    let invalid = dir.path().join("invalid.mp4");
    let error = cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": invalid.display().to_string(),
                "profile": "cinema_magic",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("profile"), "{error}");
    assert!(!invalid.exists());
}

#[test]
fn overlay_remove_writes_every_supported_output_and_rejects_unsupported() {
    let dir = ScratchDir::new("overlay-formats");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);

    let mov = dir.path().join("overlay.mov");
    let mkv = dir.path().join("overlay.mkv");
    let png = dir.path().join("overlay.png");
    for output in [&mov, &mkv, &png] {
        cli_ok(
            &data,
            &[
                "--overlay-removal",
                "remove",
                &json!({
                    "frames": list,
                    "output": output.display().to_string(),
                })
                .to_string(),
            ],
        );
    }
    assert_mp4_or_mov(&mov, b"qt  ");
    assert_mkv(&mkv);
    assert_png_size(&png, 64, 48);

    // Unsupported extensions fail with exit 1 and zero bytes written.
    for name in ["overlay.avi", "overlay.bmp", "overlay.webm", "overlay.jpg", "overlay_noext"] {
        let output = dir.path().join(name);
        let error = cli_fail(
            &data,
            &[
                "--overlay-removal",
                "remove",
                &json!({
                    "frames": list,
                    "output": output.display().to_string(),
                })
                .to_string(),
            ],
        );
        assert!(error.contains("extension") || error.contains("format"), "{error}");
        assert!(!output.exists(), "{name} leaves zero bytes behind");
    }

    // Existing output is never overwritten.
    let existing = dir.path().join("existing.mp4");
    fs::write(&existing, b"keep me").unwrap();
    let error = cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": existing.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("exists"), "{error}");
    assert_eq!(fs::read(&existing).unwrap(), b"keep me");
}

#[test]
fn frame_crop_detects_bars_and_applies_real_cropped_outputs() {
    let dir = ScratchDir::new("frame-crop-apply");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    let letterbox = bar_picture(dir.path(), "letterbox.ppm", 8, 8, 0, 0);
    let report = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": letterbox.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(report["kind"], "letterbox");
    assert_eq!(report["borders"]["top"], 8);
    assert_eq!(report["borders"]["bottom"], 8);
    assert_eq!(report["borders"]["left"], 0);
    assert_eq!(report["borders"]["right"], 0);
    assert_eq!(report["crop_width"], 64);
    assert_eq!(report["crop_height"], 32);
    assert_eq!(report["cropped"], true);
    assert!(report.get("proposed_crop").is_none());

    // A reviewed adjustment is rechecked against this picture and the
    // caller's limit even if it came from a previous detection.
    let adjusted = dir.path().join("accepted.ppm");
    let apply = |bounds: &str| {
        json!({"source": letterbox, "output": adjusted, "accepted_crop": bounds,
               "peer_max_shrink_percent": 25}).to_string()
    };
    for invalid in ["", "2,8,0,32", "0,8,63,32", "0,6,64,32", "0,8,46,32", "0,8,64,32,0"] {
        let err = cli_fail(&data, &["--frame-crop", "apply", &apply(invalid)]);
        assert!(err.contains("accepted_crop"), "{err}");
        assert!(!adjusted.exists());
    }
    cli_ok(&data, &["--frame-crop", "apply", &apply("8,12,48,24")]);
    let (width, height, _) = read_ppm(&adjusted);
    assert_eq!((width, height), (48, 24));

    let pillarbox = bar_picture(dir.path(), "pillarbox.ppm", 0, 0, 8, 8);
    let report = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": pillarbox.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(report["kind"], "pillarbox");
    assert_eq!(report["borders"]["left"], 8);
    assert_eq!(report["borders"]["right"], 8);
    assert_eq!(report["crop_width"], 48);
    assert_eq!(report["crop_height"], 48);
    assert_eq!(report["cropped"], true);

    let window = bar_picture(dir.path(), "window.ppm", 8, 8, 8, 8);
    let report = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": window.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(report["kind"], "letterbox-and-pillarbox");
    assert_eq!(report["crop_width"], 48);
    assert_eq!(report["crop_height"], 32);
    assert_eq!(report["x"], 8);
    assert_eq!(report["y"], 8);

    let mp4 = dir.path().join("crop.mp4");
    let applied = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": letterbox.display().to_string(),
                "output": mp4.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(applied["format"], "mp4");
    assert_eq!(applied["width"], 64);
    assert_eq!(applied["height"], 32);
    assert!(applied["bytes"].as_u64().unwrap() > 64);
    assert_mp4_or_mov(&mp4, b"isom");

    let back = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": mp4.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(back["width"], 64);
    assert_eq!(back["height"], 32);
    assert_eq!(back["kind"], "none");
    assert_eq!(back["cropped"], false);

    let mov = dir.path().join("crop.mov");
    let mkv = dir.path().join("crop.mkv");
    let png = dir.path().join("crop.png");
    let ppm = dir.path().join("crop.ppm");
    for output in [&mov, &mkv, &png, &ppm] {
        cli_ok(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": pillarbox.display().to_string(),
                    "output": output.display().to_string(),
                })
                .to_string(),
            ],
        );
    }
    assert_mp4_or_mov(&mov, b"qt  ");
    assert_mkv(&mkv);
    assert_png_size(&png, 48, 48);
    let (w, h, _) = read_ppm(&ppm);
    assert_eq!((w, h), (48, 48));

    for bad_name in ["crop.webm", "crop.avi", "crop.bmp", "crop_noext"] {
        let unsupported = dir.path().join(bad_name);
        let error = cli_fail(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": letterbox.display().to_string(),
                    "output": unsupported.display().to_string(),
                })
                .to_string(),
            ],
        );
        assert!(error.contains("extension") || error.contains("format"), "{error}");
        assert!(!unsupported.exists(), "{bad_name} must leave zero bytes");
    }
}

#[test]
fn frame_crop_proposal_obeys_saved_limit_and_needs_explicit_acceptance() {
    let dir = ScratchDir::new("review-crop");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let picture = bar_picture(dir.path(), "review.ppm", 8, 8, 0, 0);
    cli_ok(
        &data,
        &["--settings-set", "crop.peer_max_shrink_percent=25"],
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/chat", listener.local_addr().unwrap());
    fs::write(
        data.join("providers.json"),
        json!({
            "enabled": true,
            "providers": [{"id":"local-peer","kind":"chat","url":url,"capabilities":["vision"]}]
        })
        .to_string(),
    )
    .unwrap();
    let peer = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut reader = BufReader::new(&stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.strip_prefix("Content-Length:") {
                length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let request = String::from_utf8(body).unwrap();
        assert!(request.contains("64 by 48"));
        assert!(!request.contains("review.ppm"));
        let answer = json!({"top":25,"bottom":25,"left":25,"right":25}).to_string();
        let reply = json!({"choices":[{"message":{"content":answer}}]}).to_string();
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
    });
    let request = json!({"source":picture}).to_string();
    let detected = cli_ok(&data, &["--frame-crop", "detect", &request]);
    assert_eq!(detected["proposed_crop"], "8,12,48,24", "{detected}");
    peer.join().unwrap();
    let mut apply = json!({"source":picture, "output":dir.path().join("measured.ppm")});
    let measured = cli_ok(&data, &["--frame-crop", "apply", &apply.to_string()]);
    assert_eq!(measured["width"], 64);
    assert_eq!(measured["height"], 32);
    apply["output"] = json!(dir.path().join("accepted.ppm"));
    apply["accepted_crop"] = detected["proposed_crop"].clone();
    let reviewed = cli_ok(&data, &["--frame-crop", "apply", &apply.to_string()]);
    assert_eq!(reviewed["width"], 48);
    assert_eq!(reviewed["height"], 24);
}

#[test]
fn frame_crop_reads_saved_settings_request_overrides_and_layout() {
    let dir = ScratchDir::new("frame-crop-settings");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(dir.path(), "settings.ppm", 8, 8, 0, 0);

    let positional = || cli_ok(&data, &["--frame-crop", letterbox.to_str().unwrap()]);
    let before = positional();
    assert_eq!(before["measured"]["borders"]["top"], 8);
    cli_ok(&data, &["--settings-set", "crop.min_bar=10"]);
    assert_eq!(positional()["measured"]["borders"]["top"], 0);
    let report = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": letterbox.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(report["borders"]["top"], 0);
    assert_eq!(report["borders"]["bottom"], 0);
    assert_eq!(report["kind"], "none");

    let stated = cli_ok(&data, &["--settings-get", "crop.min_bar"]);
    assert_eq!(stated["value"], 10);

    let explicit = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({
                "source": letterbox.display().to_string(),
                "min_bar": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(explicit["borders"]["top"], 8);
    assert_eq!(explicit["borders"]["bottom"], 8);
    assert_eq!(explicit["kind"], "letterbox");

    // Out-of-range registry settings are refused without poisoning studio.json.
    for pair in [
        "crop.min_bar=0",
        "crop.black_luma=-1",
        "crop.black_luma=256",
        "crop.black_spread=300",
        "crop.max_bar_percent=101",
        "crop.peer_max_shrink_percent=101",
        "crop.video_bitrate_kbps=0",
        "overlay.video_bitrate_kbps=4294967296",
        "overlay.dilate_radius=65",
        "overlay.intermittent_min_frames=1",
        "overlay.relative_change=0",
        "overlay.max_region_fraction=0",
        "overlay.corner_margin_fraction=0",
        "overlay.corner_margin_fraction=1",
        "overlay.ticker_max_height_fraction=0",
        "overlay.intermittent_shift=0.5",
        "overlay.intermittent_band=0.1",
        "overlay.profile=bogus",
    ] {
        let error = cli_fail(&data, &["--settings-set", pair]);
        assert!(!error.is_empty(), "{pair} must be refused");
    }

    // Layout action works via both `layout` and `source` keys, and refuses both at once.
    let layout = dir.path().join("layout.json");
    fs::write(
        &layout,
        json!({
            "displays": [
                {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale_percent": 100},
                {"x": 1920, "y": 0, "width": 1280, "height": 720, "scale_percent": 100}
            ],
            "active": [true, true],
            "point": [1900, 100],
            "space": "physical"
        })
        .to_string(),
    )
    .unwrap();
    for key in ["layout", "source"] {
        let measured = cli_ok(
            &data,
            &[
                "--frame-crop",
                "layout",
                &json!({ key: layout.display().to_string() }).to_string(),
            ],
        );
        assert_eq!(measured["space"], "physical");
        assert_eq!(measured["focus"], 0);
        assert_eq!(measured["displays"].as_array().unwrap().len(), 2);
        assert_eq!(measured["bounds"]["width"], 3200);
        assert_eq!(measured["bounds"]["height"], 720);
    }
    cli_fail(
        &data,
        &[
            "--frame-crop",
            "layout",
            &json!({
                "source": layout.display().to_string(),
                "layout": layout.display().to_string(),
            })
            .to_string(),
        ],
    );
}

#[test]
fn mcp_tools_list_declares_strict_schemas_and_all_three_call_forms_work() {
    let dir = ScratchDir::new("mcp-schemas");
    let data = dir.path().join("data");
    let server = Harness::start(&data);
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);
    let letterbox = bar_picture(dir.path(), "rpc-letterbox.ppm", 8, 8, 0, 0);

    let tools = server.tools();
    let overlay_tool = tools
        .iter()
        .find(|t| t["name"] == "overlay_removal")
        .expect("overlay_removal in tools/list");
    let crop_tool = tools
        .iter()
        .find(|t| t["name"] == "frame_crop")
        .expect("frame_crop in tools/list");

    // Verify explicit `additionalProperties: false` and exact property types/ranges.
    let o_schema = &overlay_tool["inputSchema"];
    assert_eq!(o_schema["additionalProperties"], json!(false));
    let op = &o_schema["properties"];
    assert_eq!(op["action"], json!({"type": "string", "enum": ["detect", "remove"]}));
    assert_eq!(op["profile"], json!({"type": "string", "enum": ["screen_capture", "tape_restoration"]}));
    assert_eq!(op["source"], json!({"type": "string", "minLength": 1}));
    assert_eq!(op["output"], json!({"type": "string", "minLength": 1}));
    assert_eq!(op["frames"]["type"], json!("array"));
    assert_eq!(op["frames"]["minItems"], json!(1));
    assert_eq!(op["dilate_radius"], json!({"type": "integer", "minimum": 0, "maximum": 64}));
    assert_eq!(op["ring_margin"], json!({"type": "integer", "minimum": 1, "maximum": 64}));
    assert_eq!(op["inpaint_radius"], json!({"type": "integer", "minimum": 1, "maximum": 32}));
    assert_eq!(op["inpaint_iterations"], json!({"type": "integer", "minimum": 1, "maximum": 256}));
    assert_eq!(op["video_codec"], json!({"type": "string", "enum": ["h264", "h264_intra", "hevc_intra", "prores_422", "prores_422_hq", "v210"]}));
    assert_eq!(op["pixel_format"], json!({"type": "string", "enum": ["auto", "yuv420p", "yuv422p10le"]}));
    assert_eq!(op["rate_control"], json!({"type": "string", "enum": ["vbr_1pass", "vbr_2pass", "cbr", "cqp", "crf", "lossless"]}));
    assert_eq!(op["video_max_bitrate_kbps"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));
    assert_eq!(op["qp_crf"], json!({"type": "integer", "minimum": 0, "maximum": 51}));
    assert_eq!(op["fps_sync"], json!({"type": "string", "enum": ["conform_cfr", "retime_audio", "strict"]}));
    assert_eq!(op["audio_codec"], json!({"type": "string", "enum": ["passthrough", "aac", "pcm_s16le", "pcm_s24le"]}));
    assert_eq!(op["min_region_area"], json!({"type": "integer", "minimum": 1}));
    assert_eq!(op["intermittent_min_frames"], json!({"type": "integer", "minimum": 2}));
    assert_eq!(op["relative_change"], json!({"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0}));
    assert_eq!(op["corner_margin_fraction"], json!({"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0}));
    assert_eq!(op["intermittent_shift"], json!({"type": "number", "minimum": 1.0}));
    assert_eq!(op["intermittent_band"], json!({"type": "number", "minimum": 0.5}));
    assert_eq!(op["video_bitrate_kbps"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));

    let c_schema = &crop_tool["inputSchema"];
    assert_eq!(c_schema["additionalProperties"], json!(false));
    let cp = &c_schema["properties"];
    assert_eq!(cp["action"], json!({"type": "string", "enum": ["detect", "layout", "apply"]}));
    assert_eq!(cp["source"], json!({"type": "string", "minLength": 1}));
    assert_eq!(cp["layout"], json!({"type": "string", "minLength": 1}));
    assert_eq!(cp["output"], json!({"type": "string", "minLength": 1}));
    assert_eq!(cp["black_luma"], json!({"type": "integer", "minimum": 0, "maximum": 255}));
    assert_eq!(cp["black_spread"], json!({"type": "integer", "minimum": 0, "maximum": 255}));
    assert_eq!(cp["min_bar"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));
    assert_eq!(cp["max_bar_percent"], json!({"type": "integer", "minimum": 0, "maximum": 100}));
    assert_eq!(cp["peer_max_shrink_percent"], json!({"type": "integer", "minimum": 0, "maximum": 100}));
    assert_eq!(cp["accepted_crop"]["type"], "string");
    assert_eq!(cp["video_bitrate_kbps"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));
    assert_eq!(cp["video_max_bitrate_kbps"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));
    assert_eq!(cp["video_codec"], json!({"type": "string", "enum": ["h264", "h264_intra", "hevc_intra", "prores_422", "prores_422_hq", "v210"]}));
    assert_eq!(cp["pixel_format"], json!({"type": "string", "enum": ["auto", "yuv420p", "yuv422p10le"]}));
    assert_eq!(cp["rate_control"], json!({"type": "string", "enum": ["vbr_1pass", "vbr_2pass", "cbr", "cqp", "crf", "lossless"]}));
    assert_eq!(cp["fps_sync"], json!({"type": "string", "enum": ["conform_cfr", "retime_audio", "strict"]}));
    assert_eq!(cp["audio_codec"], json!({"type": "string", "enum": ["passthrough", "aac", "pcm_s16le", "pcm_s24le"]}));

    // All three MCP call forms (direct, input object, input text) + direct JSON-RPC method.
    let overlay_payload = json!({"action": "detect", "frames": list});
    let r_direct = server.ok("overlay_removal", overlay_payload.clone());
    let r_obj = server.ok("overlay_removal", json!({"input": overlay_payload.clone()}));
    let r_text = server.ok("overlay_removal", json!({"input": overlay_payload.to_string()}));
    let r_rpc = server.rpc_method("overlay_removal", overlay_payload.clone());
    for res in [&r_direct, &r_obj, &r_text, &r_rpc["result"]] {
        assert!(res["region_count"].as_u64().unwrap() >= 1, "{res}");
        assert_eq!(res["regions"][0]["kind"], "bug");
    }

    let crop_payload = json!({"action": "detect", "source": letterbox.display().to_string()});
    let c_direct = server.ok("frame_crop", crop_payload.clone());
    let c_obj = server.ok("frame_crop", json!({"input": crop_payload.clone()}));
    let c_text = server.ok("frame_crop", json!({"input": crop_payload.to_string()}));
    let c_rpc = server.rpc_method("frame_crop", crop_payload.clone());
    for res in [&c_direct, &c_obj, &c_text, &c_rpc["result"]] {
        assert_eq!(res["kind"], "letterbox", "{res}");
        assert_eq!(res["borders"]["top"], 8);
    }

    // Mixing `input` with direct arguments is refused.
    server.fails(
        "overlay_removal",
        json!({"input": overlay_payload, "action": "detect"}),
    );
    server.fails(
        "frame_crop",
        json!({"input": crop_payload, "action": "detect"}),
    );

    // Runtime settings via MCP `settings_set` affect live calls.
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "10"}));
    let hidden = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(hidden["borders"]["top"], 0);
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "1"}));
    let shown = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(shown["borders"]["top"], 8);

    let accepted = dir.path().join("reviewed.ppm");
    let response = server.ok("frame_crop", json!({
        "action":"apply", "source":letterbox, "output":accepted, "accepted_crop":"4,10,56,28"
    }));
    assert_eq!((response["width"].as_u64(), response["height"].as_u64()), (Some(56), Some(28)));

    // Genuine container output + anti-spoofing over MCP.
    let mkv = dir.path().join("rpc-clean.mkv");
    let removed = server.ok(
        "overlay_removal",
        json!({
            "action": "remove",
            "frames": list,
            "output": mkv.display().to_string(),
        }),
    );
    assert_eq!(removed["format"], "mkv");
    assert!(removed["bytes"].as_u64().unwrap() > 32);
    assert_mkv(&mkv);

    let bogus = dir.path().join("rpc-crop.avi");
    let error = server.fails(
        "frame_crop",
        json!({
            "action": "apply",
            "source": letterbox.display().to_string(),
            "output": bogus.display().to_string(),
        }),
    );
    assert!(error.contains("extension") || error.contains("format"), "{error}");
    assert!(!bogus.exists(), "MCP refusal leaves zero bytes");
    assert_eq!(server.rpc_method("ping", json!({}))["result"], json!({}));
    let recovered = server.ok("overlay_removal", json!({"frames": list}));
    assert_eq!(recovered["region_count"], r_direct["region_count"]);
    assert_eq!(server.tools(), tools);
}

#[test]
fn saved_operation_defaults_validated_identically_across_cli_mcp_and_dotted_settings_set() {
    let dir = ScratchDir::new("defaults-parity");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);
    let letterbox = bar_picture(dir.path(), "defaults-letterbox.ppm", 8, 8, 0, 0);

    let server = Harness::start(&data);
    let studio_path = data.join("studio.json");
    let baseline_bytes = read_bytes_opt(&studio_path);

    let bad_overlay_defaults = [
        r#"{"bogus":1}"#,
        r#"{"source":"/x.ppm"}"#,
        r#"{"frames":["/x.ppm"]}"#,
        r#"{"output":"/x.mp4"}"#,
        r#"{"action":"detect"}"#,
        r#"{"fps":25}"#,
        r#"{"overlay.min_region_area":10}"#,
        r#"{"profile":null}"#,
        r#"{"profile":""}"#,
        r#"{"profile":"   "}"#,
        r#"{"profile":"unknown"}"#,
        r#"{"profile":123}"#,
        r#"{"change_threshold":null}"#,
        r#"{"change_threshold":"4.0"}"#,
        r#"{"change_threshold":-1}"#,
        r#"{"relative_change":0}"#,
        r#"{"relative_change":1.5}"#,
        r#"{"corner_margin_fraction":0}"#,
        r#"{"corner_margin_fraction":1}"#,
        r#"{"min_region_area":0}"#,
        r#"{"min_region_area":null}"#,
        r#"{"min_region_area":"48"}"#,
        r#"{"min_region_area":48.5}"#,
        r#"{"min_region_area":true}"#,
        r#"{"dilate_radius":65}"#,
        r#"{"dilate_radius":-1}"#,
        r#"{"intermittent_min_frames":1}"#,
        r#"{"intermittent_shift":0.5}"#,
        r#"{"intermittent_band":0.25}"#,
        r#"{"video_bitrate_kbps":0}"#,
        r#"{"video_bitrate_kbps":null}"#,
        r#"{"video_bitrate_kbps":"8000"}"#,
        "not-json",
        "[]",
        "null",
        "",
        "   ",
    ];

    let bad_crop_defaults = [
        r#"{"bogus":1}"#,
        r#"{"source":"/x.ppm"}"#,
        r#"{"output":"/x.mp4"}"#,
        r#"{"layout":"/x.json"}"#,
        r#"{"action":"detect"}"#,
        r#"{"fps":25}"#,
        r#"{"crop.min_bar":2}"#,
        r#"{"black_luma":null}"#,
        r#"{"black_luma":"24"}"#,
        r#"{"black_luma":24.0}"#,
        r#"{"black_luma":true}"#,
        r#"{"black_luma":-1}"#,
        r#"{"black_luma":256}"#,
        r#"{"black_spread":256}"#,
        r#"{"min_bar":0}"#,
        r#"{"min_bar":null}"#,
        r#"{"max_bar_percent":101}"#,
        r#"{"max_bar_percent":-1}"#,
        r#"{"peer_max_shrink_percent":101}"#,
        r#"{"video_bitrate_kbps":0}"#,
        r#"{"video_bitrate_kbps":null}"#,
        "not-json",
        "[]",
        "null",
        "",
        "   ",
    ];

    for (key, cases) in [
        ("overlay_removal", bad_overlay_defaults.as_slice()),
        ("frame_crop", bad_crop_defaults.as_slice()),
    ] {
        let mut reg = disc_library::settings_registry::SettingsRegistry::new();
        for bad in cases {
            // 1. CLI --settings-set
            cli_fail(&data, &["--settings-set", &format!("{key}={bad}")]);
            assert_eq!(
                read_bytes_opt(&studio_path),
                baseline_bytes,
                "CLI --settings-set mutated studio.json on {key}={bad}"
            );

            // 2. MCP settings_set
            server.fails("settings_set", json!({"key": key, "value": bad}));
            assert_eq!(
                read_bytes_opt(&studio_path),
                baseline_bytes,
                "MCP settings_set mutated studio.json on {key}={bad}"
            );

            // 3. Dotted JSON-RPC settings.set on --serve
            let dotted = server.rpc_method("settings.set", json!({"key": key, "value": bad}));
            assert!(
                dotted.get("error").is_some(),
                "dotted settings.set must refuse {key}={bad}, got {dotted}"
            );
            assert_eq!(
                read_bytes_opt(&studio_path),
                baseline_bytes,
                "dotted settings.set mutated studio.json on {key}={bad}"
            );

            // 4. Direct settings_registry::rpc_dispatch dotted settings.set
            let direct_reply: V = serde_json::from_str(
                &disc_library::settings_registry::rpc_dispatch(
                    &mut reg,
                    &json!({"method": "settings.set", "key": key, "value": bad}).to_string(),
                ),
            )
            .unwrap();
            assert_eq!(
                direct_reply["ok"],
                json!(false),
                "settings_registry::rpc_dispatch must refuse {key}={bad}"
            );
        }
    }

    // Later live calls are completely unpoisoned across CLI and MCP.
    let cli_o = cli_ok(&data, &["--overlay-removal", &frames_json(&frames)]);
    assert!(cli_o["region_count"].as_u64().unwrap() >= 1);
    let mcp_o = server.ok("overlay_removal", json!({"action": "detect", "frames": list}));
    assert!(mcp_o["region_count"].as_u64().unwrap() >= 1);

    let cli_c = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": letterbox.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(cli_c["kind"], "letterbox");

    // Valid saved defaults via dotted settings.set and MCP settings_set apply cleanly!
    let set_o = server.rpc_method(
        "settings.set",
        json!({"key": "overlay_removal", "value": r#"{"min_region_area":1000}"#}),
    );
    assert!(set_o.get("result").is_some(), "{set_o}");
    let hidden_o = server.ok("overlay_removal", json!({"action": "detect", "frames": list}));
    assert_eq!(hidden_o["region_count"], 0);

    server.ok(
        "settings_set",
        json!({"key": "frame_crop", "value": r#"{"min_bar":10}"#}),
    );
    let hidden_c = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(hidden_c["kind"], "none");

    // Explicit request fields still outrank saved operation defaults.
    let override_c = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string(), "min_bar": 2}),
    );
    assert_eq!(override_c["kind"], "letterbox");
}

#[test]
fn strict_refusal_of_invalid_inputs_duplicate_cli_flags_and_corrupt_sources() {
    let dir = ScratchDir::new("strict-refusals");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);
    let letterbox = bar_picture(dir.path(), "valid.ppm", 8, 8, 0, 0);
    let layout = dir.path().join("layout.json");
    fs::write(
        &layout,
        json!({
            "displays": [{"x": 0, "y": 0, "width": 1920, "height": 1080, "scale_percent": 100}],
            "space": "physical"
        })
        .to_string(),
    )
    .unwrap();
    let out_mp4 = dir.path().join("should-not-exist.mp4");

    let server = Harness::start(&data);

    let assert_all_refused = |op: &str, flag: &str, payload: V| {
        // CLI
        cli_fail(&data, &[flag, &payload.to_string()]);
        // MCP direct
        server.fails(op, payload.clone());
        // MCP input object
        server.fails(op, json!({"input": payload.clone()}));
        // MCP input text
        server.fails(op, json!({"input": payload.to_string()}));
        assert!(!out_mp4.exists(), "refused call wrote output for {payload}");
    };

    // overlay_removal invalid payloads: unknown fields, wrong types, null/blank action & optionals.
    for payload in [
        // Unknown fields / wrong action fields
        json!({"action": "detect", "frames": list, "bogus": 1}),
        json!({"action": "detect", "frames": list, "output": out_mp4.display().to_string()}),
        json!({"action": "detect", "frames": list, "video_bitrate_kbps": 8000}),
        json!({"action": "detect", "frames": [{"path": list[0], "extra": 1}]}),
        json!({"action": "detect", "source": list[0], "frames": list}),
        // action: null / empty / blank / wrong type / unknown
        json!({"action": null, "frames": list}),
        json!({"action": "", "frames": list}),
        json!({"action": "   ", "frames": list}),
        json!({"action": 42, "frames": list}),
        json!({"action": "clean", "frames": list}),
        // Present null / empty / blank optional fields & wrong types
        json!({"action": "detect", "frames": list, "profile": null}),
        json!({"action": "detect", "frames": list, "profile": ""}),
        json!({"action": "detect", "frames": list, "profile": "   "}),
        json!({"action": "detect", "frames": list, "profile": 123}),
        json!({"action": "detect", "frames": list, "change_threshold": null}),
        json!({"action": "detect", "frames": list, "change_threshold": "4.0"}),
        json!({"action": "detect", "frames": list, "min_region_area": null}),
        json!({"action": "detect", "frames": list, "min_region_area": "48"}),
        json!({"action": "detect", "frames": list, "min_region_area": 48.0}),
        json!({"action": "detect", "frames": list, "min_region_area": true}),
        json!({"action": "detect", "frames": list, "fps": null}),
        json!({"action": "detect", "frames": list, "fps": ""}),
        json!({"action": "detect", "frames": list, "fps": "   "}),
        json!({"action": "detect", "frames": list, "fps": 0}),
        json!({"action": "detect", "frames": list, "fps": -25}),
        json!({"action": "detect", "source": null}),
        json!({"action": "detect", "source": ""}),
        json!({"action": "detect", "source": "   "}),
        json!({"action": "detect", "frames": null}),
        json!({"action": "detect", "frames": []}),
        json!({"action": "detect", "frames": [""]}),
        json!({"action": "detect", "frames": ["   "]}),
        json!({"action": "detect", "frames": [null]}),
        json!({"action": "detect", "frames": [{"path": ""}]}),
        json!({"action": "remove", "frames": list, "output": null}),
        json!({"action": "remove", "frames": list, "output": ""}),
        json!({"action": "remove", "frames": list, "output": "   "}),
        json!({"action": "remove", "frames": list, "output": out_mp4.display().to_string(), "video_bitrate_kbps": null}),
        json!({"action": "remove", "frames": list, "output": out_mp4.display().to_string(), "video_bitrate_kbps": 0}),
        json!({"action": "remove", "frames": list, "output": out_mp4.display().to_string(), "video_bitrate_kbps": "8000"}),
    ] {
        assert_all_refused("overlay_removal", "--overlay-removal", payload);
    }

    // frame_crop invalid payloads: unknown fields, wrong types, null/blank action & optionals.
    for payload in [
        // Unknown fields / wrong action fields
        json!({"action": "detect", "source": letterbox.display().to_string(), "bogus": 1}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "video_bitrate_kbps": 8000}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "layout": layout.display().to_string()}),
        json!({"action": "detect", "frames": list}),
        json!({"action": "layout", "layout": layout.display().to_string(), "min_bar": 2}),
        json!({"action": "layout", "layout": layout.display().to_string(), "output": out_mp4.display().to_string()}),
        // action: null / empty / blank / wrong type / unknown
        json!({"action": null, "source": letterbox.display().to_string()}),
        json!({"action": "", "source": letterbox.display().to_string()}),
        json!({"action": "   ", "source": letterbox.display().to_string()}),
        json!({"action": 1, "source": letterbox.display().to_string()}),
        json!({"action": "crop", "source": letterbox.display().to_string()}),
        // Present null / empty / blank optional fields & wrong types
        json!({"action": "detect", "source": null}),
        json!({"action": "detect", "source": ""}),
        json!({"action": "detect", "source": "   "}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "black_luma": null}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "black_luma": "24"}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "black_luma": 24.0}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "black_luma": 400}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "max_bar_percent": 120}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "min_bar": 0}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "fps": null}),
        json!({"action": "detect", "source": letterbox.display().to_string(), "fps": ""}),
        json!({"action": "layout", "layout": null}),
        json!({"action": "layout", "layout": ""}),
        json!({"action": "layout", "layout": "   "}),
        json!({"action": "layout", "source": null}),
        json!({"action": "layout", "source": ""}),
        json!({"action": "layout", "source": "   "}),
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": null}),
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": ""}),
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": "   "}),
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": out_mp4.display().to_string(), "video_bitrate_kbps": null}),
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": out_mp4.display().to_string(), "video_bitrate_kbps": 0}),
    ] {
        assert_all_refused("frame_crop", "--frame-crop", payload);
    }

    // Duplicate CLI flags must fail cleanly with exit 1.
    let valid_overlay_json = json!({"frames": list}).to_string();
    let valid_crop_json = json!({"source": letterbox.display().to_string()}).to_string();
    let dup_overlay_action = json!({"action": "detect", "frames": list}).to_string();
    let dup_crop_action = json!({"action": "detect", "source": letterbox.display().to_string()}).to_string();
    let layout_str = layout.display().to_string();
    let letterbox_str = letterbox.display().to_string();
    let duplicated = format!(r#"{{"source":{},"min_bar":1,"min_bar":2}}"#, json!(letterbox));
    cli_fail(&data, &["--frame-crop", "detect", &duplicated]);
    cli_fail(&data, &["--frame-crop", &duplicated]);
    server.fails("frame_crop", json!({"input": duplicated}));
    for bad_cli in [
        vec!["--overlay-removal", "--overlay-removal", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "detect", dup_overlay_action.as_str()],
        vec!["--overlay-removal", "detect", "detect", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "   ", valid_overlay_json.as_str()],
        vec!["--frame-crop", "--frame-crop", valid_crop_json.as_str()],
        vec!["--frame-crop", "detect", dup_crop_action.as_str()],
        vec!["--frame-crop", "detect", "detect", valid_crop_json.as_str()],
        vec!["--frame-crop", "--layout", layout_str.as_str(), "--layout", layout_str.as_str()],
        vec!["--frame-crop", letterbox_str.as_str(), letterbox_str.as_str()],
        vec!["--frame-crop"],
        vec!["--overlay-detect", letterbox_str.as_str(), "--overlay-detect", letterbox_str.as_str()],
        vec!["--settings-set", "crop.min_bar=2", "--settings-set", "crop.min_bar=4"],
    ] {
        cli_fail(&data, &bad_cli);
    }

    // Missing and corrupt source files fail cleanly with zero bytes written.
    let missing_ppm = dir.path().join("does-not-exist.ppm");
    let corrupt_ppm = dir.path().join("corrupt.ppm");
    fs::write(&corrupt_ppm, b"P6\n64 48\n255\ntruncated").unwrap();
    let corrupt_mp4 = dir.path().join("corrupt.mp4");
    fs::write(&corrupt_mp4, b"not an mp4 container").unwrap();
    let corrupt_layout = dir.path().join("corrupt-layout.json");
    fs::write(&corrupt_layout, b"{broken json").unwrap();
    let small_frame = dir.path().join("small-16x16.ppm");
    write_ppm(&small_frame, 16, 16, &vec![128u8; 16 * 16 * 3]);

    for payload in [
        json!({"action": "remove", "source": missing_ppm.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "remove", "source": corrupt_ppm.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "remove", "source": corrupt_mp4.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "remove", "frames": [list[0], small_frame.display().to_string()], "output": out_mp4.display().to_string()}),
        json!({"action": "remove", "source": letterbox.display().to_string(), "output": out_mp4.display().to_string()}),
    ] {
        assert_all_refused("overlay_removal", "--overlay-removal", payload);
    }

    for payload in [
        json!({"action": "apply", "source": missing_ppm.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "apply", "source": corrupt_ppm.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "apply", "source": corrupt_mp4.display().to_string(), "output": out_mp4.display().to_string()}),
        json!({"action": "layout", "layout": dir.path().join("missing-layout.json").display().to_string()}),
        json!({"action": "layout", "layout": corrupt_layout.display().to_string()}),
    ] {
        assert_all_refused("frame_crop", "--frame-crop", payload);
    }
}

#[test]
fn operations_widget_declares_both_operations_with_canonical_digest() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&path).expect("read operations widget declaration");
    let mut document: V = serde_json::from_str(&text).expect("valid widget JSON");
    let declared = document
        .as_object_mut()
        .unwrap()
        .remove("content_digest")
        .and_then(|value| value.as_str().map(str::to_string))
        .expect("declaration carries content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical serde JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "widget digest matches canonical serde JSON");

    let controls = document["controls"].as_object().expect("controls declared");
    let overlay = &controls["overlay_removal"];
    let overlay_actions: Vec<&str> = overlay["actions"]
        .as_array()
        .expect("overlay_removal actions declared")
        .iter()
        .map(|choice| choice.as_str().unwrap())
        .collect();
    assert_eq!(overlay_actions, ["detect", "remove"]);
    let overlay_fields: Vec<&str> = overlay["fields"]
        .as_array()
        .expect("overlay_removal fields declared")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(overlay_fields.contains(&"source:path"));
    assert!(overlay_fields.contains(&"frames:list:path.path"));
    assert!(overlay_fields.contains(&"fps:text"));
    assert!(overlay_fields.contains(&"profile:choice:screen_capture|tape_restoration"));
    assert!(overlay_fields.contains(&"video_bitrate_kbps:uint"));

    let crop = &controls["frame_crop"];
    let crop_actions: Vec<&str> = crop["actions"]
        .as_array()
        .expect("frame_crop actions declared")
        .iter()
        .map(|choice| choice.as_str().unwrap())
        .collect();
    assert_eq!(crop_actions, ["detect", "layout", "apply"]);
    let crop_fields: Vec<&str> = crop["fields"]
        .as_array()
        .expect("frame_crop fields declared")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(crop_fields.contains(&"source:path"));
    assert!(crop_fields.contains(&"output:path"));
    assert!(crop_fields.contains(&"min_bar:uint"));
    assert!(crop_fields.contains(&"fps:text"));
    assert!(crop_fields.contains(&"accepted_crop:text"));
    assert!(crop_fields.contains(&"video_bitrate_kbps:uint"));
}

fn psnr_rgb_region(
    a: &[u8],
    b: &[u8],
    width: usize,
    height: usize,
    exclude: Option<(usize, usize, usize, usize)>,
) -> f64 {
    assert_eq!(a.len(), width * height * 3);
    assert_eq!(b.len(), width * height * 3);
    let mut sse = 0.0f64;
    let mut count = 0usize;
    for y in 0..height {
        for x in 0..width {
            if let Some((x0, y0, x1, y1)) = exclude {
                if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                    continue;
                }
            }
            let idx = (y * width + x) * 3;
            for c in 0..3 {
                let d = a[idx + c] as f64 - b[idx + c] as f64;
                sse += d * d;
                count += 1;
            }
        }
    }
    if sse == 0.0 || count == 0 {
        return 99.0;
    }
    10.0 * ((255.0 * 255.0) / (sse / count as f64)).log10()
}

#[test]
fn h264_compressed_video_zero_false_positives_and_clean_logo_inpainting_e2e() {
    let dir = ScratchDir::new("h264-overlay-e2e");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let server = Harness::start(&data);

    // 1. Build a real 640x360 compressed H.264 MP4 clip with NO logo at all:
    //    static upper sky/wall gradient band (y = 0..210) + colorful moving foreground
    //    objects sweeping across y = 210..359.
    let mut clean_ppms = Vec::new();
    for frame in 0..12usize {
        let (w, h) = (640usize, 360usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                if y < 210 {
                    let t = y as f64 / 210.0;
                    rgb[idx] = (54.0 + 46.0 * t).round() as u8;
                    rgb[idx + 1] = (108.0 + 58.0 * t).round() as u8;
                    rgb[idx + 2] = (190.0 + 34.0 * t).round() as u8;
                } else {
                    let p1 = ((x as f64 + frame as f64 * 21.0) * 0.065).sin();
                    let p2 = ((y as f64 * 0.12) - frame as f64 * 0.42).cos();
                    let mut r = (76.0 + 36.0 * p1 + 20.0 * p2).clamp(16.0, 235.0) as u8;
                    let mut g = (120.0 + 32.0 * p2 - 16.0 * p1).clamp(16.0, 235.0) as u8;
                    let mut b = (70.0 + 26.0 * p1 * p2).clamp(16.0, 235.0) as u8;
                    let mover_x = (frame * 42) % (w - 72);
                    if (mover_x..mover_x + 60).contains(&x) && (240..292).contains(&y) {
                        r = 216;
                        g = 168;
                        b = 44;
                    }
                    rgb[idx] = r;
                    rgb[idx + 1] = g;
                    rgb[idx + 2] = b;
                }
            }
        }
        let ppm = dir.path().join(format!("clean640-{frame}.ppm"));
        write_ppm(&ppm, w, h, &rgb);
        clean_ppms.push(ppm);
    }
    let clean_mp4 = dir.path().join("clean_640x360.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&clean_ppms),
                "output": clean_mp4.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 2400,
            })
            .to_string(),
        ],
    );
    assert_mp4_or_mov(&clean_mp4, b"isom");

    // Verify 0 false positives across both CLI and MCP on the compressed logo-free H.264 clip!
    let cli_clean_det = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "detect",
            &json!({"source": clean_mp4.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(
        cli_clean_det["region_count"], 0,
        "CLI must detect 0 false positives on logo-free 640x360 H.264 video: {cli_clean_det}"
    );
    let mcp_clean_det = server.ok(
        "overlay_removal",
        json!({"action": "detect", "source": clean_mp4.display().to_string()}),
    );
    assert_eq!(
        mcp_clean_det["region_count"], 0,
        "MCP must detect 0 false positives on logo-free 640x360 H.264 video: {mcp_clean_det}"
    );

    let clean_removed_mp4 = dir.path().join("clean_640x360_after.mp4");
    let clean_rem = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": clean_mp4.display().to_string(),
                "output": clean_removed_mp4.display().to_string(),
                "video_bitrate_kbps": 8000,
            })
            .to_string(),
        ],
    );
    assert_eq!(clean_rem["region_count"], 0);
    assert_eq!(clean_rem["reconstructed_pixels"], 0);

    // Extract decoded frame 0 of input H.264 MP4 and output H.264 MP4 to PPM and verify high PSNR!
    let in_f0_ppm = dir.path().join("clean_in_f0.ppm");
    let out_f0_ppm = dir.path().join("clean_out_f0.ppm");
    for (src, dst) in [(&clean_mp4, &in_f0_ppm), (&clean_removed_mp4, &out_f0_ppm)] {
        cli_ok(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": src.display().to_string(),
                    "output": dst.display().to_string(),
                    "black_luma": 0,
                })
                .to_string(),
            ],
        );
    }
    let (_, _, clean_in_rgb) = read_ppm(&in_f0_ppm);
    let (_, _, clean_out_rgb) = read_ppm(&out_f0_ppm);
    let clean_psnr = psnr_rgb_region(&clean_in_rgb, &clean_out_rgb, 640, 360, None);
    assert!(
        clean_psnr > 38.0,
        "logo-free H.264 video PSNR must stay high (>38 dB), got {clean_psnr:.2} dB"
    );

    // 2. Build a real 320x240 compressed H.264 MP4 clip WITH a colored red corner logo
    //    (16..56, 16..38) over a colorful moving blue/green background, plus ground truth.
    let (w, h) = (320usize, 240usize);
    let (lx0, ly0, lx1, ly1) = (16usize, 16usize, 55usize, 37usize);
    let mut gt_frame0 = Vec::new();
    let mut logo_ppms = Vec::new();
    for frame in 0..12usize {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let u = (x as f64 + frame as f64 * 11.0) / 28.0;
                let v = (y as f64 + frame as f64 * 7.0) / 24.0;
                let wave = (u.sin() * 0.6 + v.cos() * 0.4) * 55.0;
                rgb[idx] = (65.0 + 40.0 * (x as f64 / w as f64) + wave).clamp(20.0, 220.0) as u8;
                rgb[idx + 1] =
                    (130.0 + 35.0 * (y as f64 / h as f64) + wave * 0.8).clamp(20.0, 220.0) as u8;
                rgb[idx + 2] =
                    (175.0 - 30.0 * (y as f64 / h as f64) + wave * 0.6).clamp(20.0, 230.0) as u8;
            }
        }
        if frame == 0 {
            gt_frame0 = rgb.clone();
        }
        for y in ly0..=ly1 {
            for x in lx0..=lx1 {
                let idx = (y * w + x) * 3;
                rgb[idx] = 228;
                rgb[idx + 1] = 28;
                rgb[idx + 2] = 32;
            }
        }
        let ppm = dir.path().join(format!("logo320-{frame}.ppm"));
        write_ppm(&ppm, w, h, &rgb);
        logo_ppms.push(ppm);
    }

    let logo_mp4 = dir.path().join("logo_320x240.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&logo_ppms),
                "output": logo_mp4.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 2800,
            })
            .to_string(),
        ],
    );

    let removed_mp4 = dir.path().join("logo_removed.mp4");
    let removed_rep = server.ok(
        "overlay_removal",
        json!({
            "action": "remove",
            "source": logo_mp4.display().to_string(),
            "output": removed_mp4.display().to_string(),
            "video_bitrate_kbps": 8000,
        }),
    );
    assert_eq!(
        removed_rep["region_count"], 1,
        "must detect only the 1 genuine logo on compressed H.264 video: {removed_rep}"
    );
    assert_eq!(removed_rep["regions"][0]["kind"], "bug");
    assert!(removed_rep["reconstructed_pixels"].as_u64().unwrap() > 0);

    let recheck = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "detect",
            &json!({"source": removed_mp4.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(recheck["region_count"], 0, "logo must be gone after removal");

    let src_f0_ppm = dir.path().join("logo_src_f0.ppm");
    let rem_f0_ppm = dir.path().join("logo_rem_f0.ppm");
    for (src, dst) in [(&logo_mp4, &src_f0_ppm), (&removed_mp4, &rem_f0_ppm)] {
        cli_ok(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": src.display().to_string(),
                    "output": dst.display().to_string(),
                    "black_luma": 0,
                })
                .to_string(),
            ],
        );
    }
    let (_, _, src_rgb) = read_ppm(&src_f0_ppm);
    let (_, _, rem_rgb) = read_ppm(&rem_f0_ppm);
    let exterior_psnr = psnr_rgb_region(&src_rgb, &rem_rgb, w, h, Some((12, 12, 59, 41)));
    assert!(
        exterior_psnr > 35.0,
        "untouched exterior PSNR must exceed 35 dB, got {exterior_psnr:.2} dB"
    );

    let mut before_err = 0.0f64;
    let mut after_err = 0.0f64;
    let mut rb_after = 0.0f64;
    let mut rb_gt = 0.0f64;
    let mut n_inner = 0usize;
    for y in (ly0 + 2)..=(ly1 - 2) {
        for x in (lx0 + 2)..=(lx1 - 2) {
            let idx = (y * w + x) * 3;
            for c in 0..3 {
                before_err += (src_rgb[idx + c] as f64 - gt_frame0[idx + c] as f64).abs();
                after_err += (rem_rgb[idx + c] as f64 - gt_frame0[idx + c] as f64).abs();
            }
            rb_after += rem_rgb[idx] as f64 - rem_rgb[idx + 2] as f64;
            rb_gt += gt_frame0[idx] as f64 - gt_frame0[idx + 2] as f64;
            n_inner += 1;
        }
    }
    assert!(
        after_err < 0.35 * before_err,
        "logo error must drop sharply (before={before_err:.1}, after={after_err:.1})"
    );
    let color_shift = ((rb_after - rb_gt) / n_inner as f64).abs();
    assert!(
        color_shift < 22.0,
        "color shift remained inside removed logo (R-B shift = {color_shift:.2})"
    );
}

fn ebml_id_at(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let b0 = *data.get(pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for i in 0..len {
        id = (id << 8) | u32::from(data[pos + i]);
    }
    Some((id, len))
}

fn ebml_size_at(data: &[u8], pos: usize) -> Option<(usize, usize)> {
    let b0 = *data.get(pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mut val = u64::from(b0 & ((1u8 << (8 - len)) - 1));
    for i in 1..len {
        val = (val << 8) | u64::from(data[pos + i]);
    }
    Some((val as usize, len))
}

fn ebml_encode_id(out: &mut Vec<u8>, id: u32) {
    if id > 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0xFFFF {
        let b = id.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else if id > 0xFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_encode_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        let v = 0x20_0000u32 | (len as u32);
        let b = v.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    }
}

fn ebml_wrap(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_encode_id(&mut out, id);
    ebml_encode_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn ebml_uint_elem(id: u32, val: u64) -> Vec<u8> {
    let b = val.to_be_bytes();
    let first = b.iter().position(|&x| x != 0).unwrap_or(7);
    ebml_wrap(id, &b[first..])
}

/// Inject two distinct multi-language IEEE-float PCM audio tracks (`eng` stereo
/// 48 kHz and `spa` mono 44.1 kHz) into a real H.264 `.mkv` container produced
/// by `disc-library`.
fn build_two_track_mkv_from_video_mkv(video_mkv: &Path, out_mkv: &Path) {
    let bytes = fs::read(video_mkv).expect("read seed video mkv");
    let (ebml_id, id_len) = ebml_id_at(&bytes, 0).unwrap();
    assert_eq!(ebml_id, 0x1A45_DFA3);
    let (ebml_len, sz_len) = ebml_size_at(&bytes, id_len).unwrap();
    let seg_pos = id_len + sz_len + ebml_len;
    let (seg_id, seg_id_len) = ebml_id_at(&bytes, seg_pos).unwrap();
    assert_eq!(seg_id, 0x1853_8067);
    let (seg_len, seg_sz_len) = ebml_size_at(&bytes, seg_pos + seg_id_len).unwrap();
    let seg_body = &bytes[seg_pos + seg_id_len + seg_sz_len..seg_pos + seg_id_len + seg_sz_len + seg_len];

    let mkv_pcm_track = |num: u64, lang: &[u8; 3], name: &str, rate: f64, ch: u64| -> Vec<u8> {
        let mut t = Vec::new();
        t.extend_from_slice(&ebml_uint_elem(0xD7, num));
        t.extend_from_slice(&ebml_uint_elem(0x73C5, num));
        t.extend_from_slice(&ebml_uint_elem(0x83, 2));
        t.extend_from_slice(&ebml_wrap(0x22B59C, lang));
        t.extend_from_slice(&ebml_wrap(0x536E, name.as_bytes()));
        t.extend_from_slice(&ebml_wrap(0x86, b"A_PCM/FLOAT/IEEE"));
        let mut audio = Vec::new();
        audio.extend_from_slice(&[0xB5, 0x88]);
        audio.extend_from_slice(&rate.to_be_bytes());
        audio.extend_from_slice(&ebml_uint_elem(0x9F, ch));
        audio.extend_from_slice(&ebml_uint_elem(0x6264, 32));
        t.extend_from_slice(&ebml_wrap(0xE1, &audio));
        ebml_wrap(0xAE, &t)
    };

    let pcm_block = |track_num: u8, rate: u32, ch: usize, hz: f32| -> Vec<u8> {
        let frames = (rate as usize) / 3;
        let mut payload = Vec::with_capacity(4 + frames * ch * 4);
        payload.push(0x80 | track_num);
        payload.extend_from_slice(&0i16.to_be_bytes());
        payload.push(0x80);
        for i in 0..frames {
            let s = 0.4 * (2.0 * std::f32::consts::PI * hz * (i as f32 / rate as f32)).sin();
            for c in 0..ch {
                let v = if c == 0 { s } else { -s * 0.75 };
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        ebml_wrap(0xA3, &payload)
    };

    let mut new_seg = Vec::new();
    let mut at = 0usize;
    let mut injected_blocks = false;
    while at < seg_body.len() {
        let (cid, cid_len) = ebml_id_at(seg_body, at).unwrap();
        let (clen, csz_len) = ebml_size_at(seg_body, at + cid_len).unwrap();
        let body = &seg_body[at + cid_len + csz_len..at + cid_len + csz_len + clen];
        if cid == 0x1654_AE6B {
            let mut tracks = body.to_vec();
            tracks.extend_from_slice(&mkv_pcm_track(2, b"eng", "English", 48_000.0, 2));
            tracks.extend_from_slice(&mkv_pcm_track(3, b"spa", "Spanish", 44_100.0, 1));
            new_seg.extend_from_slice(&ebml_wrap(0x1654_AE6B, &tracks));
        } else if cid == 0x1F43_B675 && !injected_blocks {
            let mut cluster = body.to_vec();
            cluster.extend_from_slice(&pcm_block(2, 48_000, 2, 440.0));
            cluster.extend_from_slice(&pcm_block(3, 44_100, 1, 880.0));
            new_seg.extend_from_slice(&ebml_wrap(0x1F43_B675, &cluster));
            injected_blocks = true;
        } else if cid == 0x1C53_BB6B {
            // Skip stale Cues offsets after modifying Tracks/Cluster sizes.
        } else {
            new_seg.extend_from_slice(&seg_body[at..at + cid_len + csz_len + clen]);
        }
        at += cid_len + csz_len + clen;
    }

    let mut out = bytes[..seg_pos].to_vec();
    out.extend_from_slice(&ebml_wrap(0x1853_8067, &new_seg));
    fs::write(out_mkv, out).expect("write 2-track seed mkv");
}

fn inspect_mp4_or_mov_sound_tracks(path: &Path) -> Vec<(String, String, u32)> {
    fn child_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let mut out = Vec::new();
        let mut at = 0usize;
        while at + 8 <= data.len() {
            let sz32 = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            let tag: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
            let (hdr, total) = if sz32 == 1 && at + 16 <= data.len() {
                (16, u64::from_be_bytes(data[at + 8..at + 16].try_into().unwrap()) as usize)
            } else if sz32 == 0 {
                (8, data.len() - at)
            } else {
                (8, sz32)
            };
            if total < hdr || at + total > data.len() {
                break;
            }
            out.push((tag, &data[at + hdr..at + total]));
            at += total;
        }
        out
    }

    let bytes = fs::read(path).expect("read mp4/mov");
    let top = child_boxes(&bytes);
    let moov = top.iter().find(|(t, _)| t == b"moov").expect("moov box").1;
    let mut tracks = Vec::new();
    for (tag, trak) in child_boxes(moov) {
        if &tag != b"trak" {
            continue;
        }
        let Some(mdia) = child_boxes(trak).into_iter().find(|(t, _)| t == b"mdia").map(|x| x.1) else {
            continue;
        };
        let mdia_children = child_boxes(mdia);
        let hdlr = mdia_children.iter().find(|(t, _)| t == b"hdlr").unwrap().1;
        if &hdlr[8..12] != b"soun" {
            continue;
        }
        let name = String::from_utf8_lossy(hdlr.get(24..).unwrap_or_default())
            .trim_end_matches('\0')
            .to_owned();
        let mdhd = mdia_children.iter().find(|(t, _)| t == b"mdhd").unwrap().1;
        let lang_off = if mdhd[0] == 1 { 32 } else { 20 };
        let packed = u16::from_be_bytes([mdhd[lang_off], mdhd[lang_off + 1]]);
        let lang = String::from_utf8_lossy(&[
            ((packed >> 10) as u8 & 31) + 0x60,
            ((packed >> 5) as u8 & 31) + 0x60,
            (packed as u8 & 31) + 0x60,
        ])
        .into_owned();
        let minf = mdia_children.iter().find(|(t, _)| t == b"minf").unwrap().1;
        let stbl = child_boxes(minf).into_iter().find(|(t, _)| t == b"stbl").unwrap().1;
        let stsz = child_boxes(stbl).into_iter().find(|(t, _)| t == b"stsz").unwrap().1;
        let sample_count = u32::from_be_bytes(stsz[8..12].try_into().unwrap());
        tracks.push((lang, name, sample_count));
    }
    tracks
}

fn inspect_mkv_sound_tracks(path: &Path) -> (Vec<(u64, String, String)>, Vec<usize>) {
    let bytes = fs::read(path).expect("read mkv");
    let (_, id_len) = ebml_id_at(&bytes, 0).unwrap();
    let (ebml_len, sz_len) = ebml_size_at(&bytes, id_len).unwrap();
    let seg_pos = id_len + sz_len + ebml_len;
    let (seg_id, seg_id_len) = ebml_id_at(&bytes, seg_pos).unwrap();
    assert_eq!(seg_id, 0x1853_8067);
    let (seg_len, seg_sz_len) = ebml_size_at(&bytes, seg_pos + seg_id_len).unwrap();
    let seg_body = &bytes[seg_pos + seg_id_len + seg_sz_len..seg_pos + seg_id_len + seg_sz_len + seg_len];

    let mut sound_tracks = Vec::new();
    let mut block_counts = Vec::new();
    let mut at = 0usize;
    while at < seg_body.len() {
        let (cid, cid_len) = ebml_id_at(seg_body, at).unwrap();
        let (clen, csz_len) = ebml_size_at(seg_body, at + cid_len).unwrap();
        let body = &seg_body[at + cid_len + csz_len..at + cid_len + csz_len + clen];
        if cid == 0x1654_AE6B {
            let mut p = 0usize;
            while p < body.len() {
                let (tid, tid_len) = ebml_id_at(body, p).unwrap();
                let (tlen, tsz_len) = ebml_size_at(body, p + tid_len).unwrap();
                let entry = &body[p + tid_len + tsz_len..p + tid_len + tsz_len + tlen];
                if tid == 0xAE {
                    let mut num = 0u64;
                    let mut kind = 0u64;
                    let mut lang = "eng".to_owned();
                    let mut name = String::new();
                    let mut q = 0usize;
                    while q < entry.len() {
                        let (fid, fid_len) = ebml_id_at(entry, q).unwrap();
                        let (flen, fsz_len) = ebml_size_at(entry, q + fid_len).unwrap();
                        let val = &entry[q + fid_len + fsz_len..q + fid_len + fsz_len + flen];
                        match fid {
                            0xD7 => {
                                num = val.iter().fold(0u64, |a, &b| (a << 8) | u64::from(b));
                            }
                            0x83 => {
                                kind = val.iter().fold(0u64, |a, &b| (a << 8) | u64::from(b));
                            }
                            0x22B59C => lang = String::from_utf8_lossy(val).into_owned(),
                            0x536E => name = String::from_utf8_lossy(val).into_owned(),
                            _ => {}
                        }
                        q += fid_len + fsz_len + flen;
                    }
                    if kind == 2 {
                        sound_tracks.push((num, lang, name));
                    }
                }
                p += tid_len + tsz_len + tlen;
            }
            block_counts = vec![0usize; sound_tracks.len()];
        } else if cid == 0x1F43_B675 {
            let mut p = 0usize;
            while p < body.len() {
                let (bid, bid_len) = ebml_id_at(body, p).unwrap();
                let (blen, bsz_len) = ebml_size_at(body, p + bid_len).unwrap();
                let val = &body[p + bid_len + bsz_len..p + bid_len + bsz_len + blen];
                if bid == 0xA3 && !val.is_empty() {
                    let (tnum, _) = ebml_size_at(val, 0).unwrap();
                    if let Some(pos) = sound_tracks.iter().position(|(n, _, _)| *n == tnum as u64) {
                        block_counts[pos] += 1;
                    }
                }
                p += bid_len + bsz_len + blen;
            }
        }
        at += cid_len + csz_len + clen;
    }
    (sound_tracks, block_counts)
}

#[test]
fn multi_track_audio_preserved_across_mp4_mov_and_mkv_for_overlay_and_frame_crop_e2e() {
    let dir = ScratchDir::new("multi-track-e2e");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let server = Harness::start(&data);

    // Build 10 letterboxed 128x96 frames carrying a static corner bug inside the content area.
    let mut ppms = Vec::new();
    for f in 0..10usize {
        let mut rgb = vec![0u8; 128 * 96 * 3];
        for y in 12..84usize {
            for x in 0..128usize {
                let idx = (y * 128 + x) * 3;
                if (8..24).contains(&x) && (18..32).contains(&y) {
                    rgb[idx] = 235;
                    rgb[idx + 1] = 235;
                    rgb[idx + 2] = 45;
                } else {
                    let phase = ((x + y + f * 9) as f32 * 0.14).sin();
                    rgb[idx] = (92.0 + 55.0 * phase) as u8;
                    rgb[idx + 1] = (132.0 - 45.0 * phase) as u8;
                    rgb[idx + 2] = 158;
                }
            }
        }
        let ppm = dir.path().join(format!("mt-{f}.ppm"));
        write_ppm(&ppm, 128, 96, &rgb);
        ppms.push(ppm);
    }

    let video_only_mkv = dir.path().join("video_only.mkv");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&ppms),
                "output": video_only_mkv.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 3000,
            })
            .to_string(),
        ],
    );
    let seed_2track_mkv = dir.path().join("seed_2track.mkv");
    build_two_track_mkv_from_video_mkv(&video_only_mkv, &seed_2track_mkv);

    // Produce 2-track MP4, MOV, and MKV source files through the shipped binary itself!
    let src_mp4 = dir.path().join("source_2track.mp4");
    let src_mov = dir.path().join("source_2track.mov");
    let src_mkv = dir.path().join("source_2track.mkv");
    for src_target in [&src_mp4, &src_mov, &src_mkv] {
        cli_ok(
            &data,
            &[
                "--overlay-removal",
                "remove",
                &json!({
                    "source": seed_2track_mkv.display().to_string(),
                    "output": src_target.display().to_string(),
                    "min_region_area": 100_000,
                    "video_bitrate_kbps": 3200,
                })
                .to_string(),
            ],
        );
    }

    let verify_two_tracks = |path: &Path, ext: &str, context: &str| {
        match ext {
            "mp4" => assert_mp4_or_mov(path, b"isom"),
            "mov" => assert_mp4_or_mov(path, b"qt  "),
            "mkv" => assert_mkv(path),
            _ => unreachable!(),
        }
        if matches!(ext, "mp4" | "mov") {
            let tracks = inspect_mp4_or_mov_sound_tracks(path);
            assert_eq!(tracks.len(), 2, "{context}: expected 2 sound tracks, got {tracks:?}");
            assert_eq!(tracks[0].0, "eng", "{context}: track 0 language");
            assert_eq!(tracks[1].0, "spa", "{context}: track 1 language");
            assert_eq!(tracks[0].1, "English", "{context}: track 0 name");
            assert_eq!(tracks[1].1, "Spanish", "{context}: track 1 name");
            assert!(tracks[0].2 > 0 && tracks[1].2 > 0, "{context}: empty audio sample table");
        } else {
            let (tracks, counts) = inspect_mkv_sound_tracks(path);
            assert_eq!(tracks.len(), 2, "{context}: expected 2 MKV sound tracks, got {tracks:?}");
            assert_eq!(tracks[0].1, "eng", "{context}: MKV track 0 language");
            assert_eq!(tracks[1].1, "spa", "{context}: MKV track 1 language");
            assert_eq!(tracks[0].2, "English", "{context}: MKV track 0 name");
            assert_eq!(tracks[1].2, "Spanish", "{context}: MKV track 1 name");
            assert!(counts[0] > 0 && counts[1] > 0, "{context}: missing MKV audio blocks {counts:?}");
        }
    };

    for (src_ext, src_path) in [("mp4", &src_mp4), ("mov", &src_mov), ("mkv", &src_mkv)] {
        verify_two_tracks(src_path, src_ext, &format!("seed->{src_ext}"));
        for out_ext in ["mp4", "mov", "mkv"] {
            // CLI frame_crop apply
            let crop_out = dir.path().join(format!("e2e_crop_{src_ext}_{out_ext}.{out_ext}"));
            let crop_rep = cli_ok(
                &data,
                &[
                    "--frame-crop",
                    "apply",
                    &json!({
                        "source": src_path.display().to_string(),
                        "output": crop_out.display().to_string(),
                    })
                    .to_string(),
                ],
            );
            assert_eq!(crop_rep["width"], 128);
            assert_eq!(crop_rep["height"], 72);
            verify_two_tracks(&crop_out, out_ext, &format!("CLI frame_crop {src_ext}->{out_ext}"));

            // MCP overlay_removal remove
            let ov_out = dir.path().join(format!("e2e_overlay_{src_ext}_{out_ext}.{out_ext}"));
            let ov_rep = server.ok(
                "overlay_removal",
                json!({
                    "action": "remove",
                    "source": src_path.display().to_string(),
                    "output": ov_out.display().to_string(),
                }),
            );
            assert_eq!(ov_rep["width"], 128);
            assert_eq!(ov_rep["height"], 96);
            assert!(
                ov_rep["reconstructed_pixels"].as_u64().unwrap() > 0,
                "{src_ext}->{out_ext}: no region rebuilt, regions={:?}",
                ov_rep["regions"]
            );
            verify_two_tracks(&ov_out, out_ext, &format!("MCP overlay_removal {src_ext}->{out_ext}"));
            if out_ext == "mp4" {
                for (label, path) in [("frame_crop", &crop_out), ("overlay_removal", &ov_out)] {
                    let sync = disc_library::media_pipeline::audio_sync::analyze_mp4_sync(path)
                        .unwrap_or_else(|e| panic!("{label} {src_ext}->mp4 sync probe failed: {e}"));
                    assert_eq!(sync.audio_tracks.len(), 2);
                    for track in &sync.audio_tracks {
                        assert!(
                            track.delta_vs_video_ms.abs() <= 60,
                            "{label} {src_ext}->mp4 track {} duration drift too large: {} ms (video={} ms, audio={} ms)",
                            track.track_index,
                            track.delta_vs_video_ms,
                            sync.video_duration_ms,
                            track.effective_end_ms
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn frame_crop_handles_black_leader_mixed_aspect_and_refuses_all_black_apply() {
    let dir = ScratchDir::new("temporal-crop-safety");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Video with 3 all-black opening frames followed by 7 visible letterboxed frames (64x48, 8px bars).
    let mut leader_ppms = Vec::new();
    for f in 0..10usize {
        let mut rgb = vec![0u8; 64 * 48 * 3];
        if f >= 3 {
            for y in 8..40usize {
                for x in 0..64usize {
                    let i = (y * 64 + x) * 3;
                    rgb[i] = (100 + (x * 2 + f * 7) % 120) as u8;
                    rgb[i + 1] = (120 + (y * 3 + f * 5) % 100) as u8;
                    rgb[i + 2] = 160;
                }
            }
        }
        let p = dir.path().join(format!("leader-{f}.ppm"));
        write_ppm(&p, 64, 48, &rgb);
        leader_ppms.push(p);
    }
    let leader_mp4 = dir.path().join("black_leader.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&leader_ppms),
                "output": leader_mp4.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 3000,
            })
            .to_string(),
        ],
    );

    let det = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": leader_mp4.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(det["all_black"], false, "{det}");
    assert_eq!(det["ambiguous"], false, "{det}");
    assert_eq!(det["black_frames"], 3, "{det}");
    assert_eq!(det["informative_frames"], 7, "{det}");
    assert_eq!(det["borders"]["top"], 8, "{det}");
    assert_eq!(det["borders"]["bottom"], 8, "{det}");
    assert_eq!(det["crop_width"], 64, "{det}");
    assert_eq!(det["crop_height"], 32, "{det}");
    assert!(det["confidence"].as_f64().unwrap() >= 0.75, "{det}");

    let leader_cropped = dir.path().join("leader_cropped.mp4");
    let applied = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": leader_mp4.display().to_string(),
                "output": leader_cropped.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(applied["width"], 64);
    assert_eq!(applied["height"], 32);

    // 2. All-black clip: detect reports non-destructive full frame + ambiguous,
    //    apply refuses without accepted_crop, and accepts explicit reviewed accepted_crop.
    let mut black_ppms = Vec::new();
    for f in 0..4usize {
        let p = dir.path().join(format!("black-{f}.ppm"));
        write_ppm(&p, 64, 48, &vec![0u8; 64 * 48 * 3]);
        black_ppms.push(p);
    }
    let black_mp4 = dir.path().join("all_black.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&black_ppms),
                "output": black_mp4.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 1500,
            })
            .to_string(),
        ],
    );
    let black_det = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": black_mp4.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(black_det["all_black"], true, "{black_det}");
    assert_eq!(black_det["ambiguous"], true, "{black_det}");
    assert_eq!(black_det["confidence"], 0.0, "{black_det}");
    assert_eq!(black_det["cropped"], false, "{black_det}");
    assert_eq!(black_det["crop_width"], 64, "{black_det}");
    assert_eq!(black_det["crop_height"], 48, "{black_det}");

    let refused_black = dir.path().join("refused_black.mp4");
    let err = cli_fail(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": black_mp4.display().to_string(),
                "output": refused_black.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(err.contains("accepted_crop") || err.contains("black"), "{err}");
    assert!(!refused_black.exists());

    let reviewed_black = dir.path().join("reviewed_black.mp4");
    let ok_black = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": black_mp4.display().to_string(),
                "output": reviewed_black.display().to_string(),
                "accepted_crop": "0,8,64,32",
            })
            .to_string(),
        ],
    );
    assert_eq!(ok_black["width"], 64);
    assert_eq!(ok_black["height"], 32);

    // 3. Mixed-aspect clip (first half letterboxed 8px, second half full-frame):
    //    must preserve full frame without cropping the taller scene.
    let mut mixed_ppms = Vec::new();
    for f in 0..8usize {
        let mut rgb = vec![0u8; 64 * 48 * 3];
        let (y0, y1) = if f < 4 { (8, 40) } else { (0, 48) };
        for y in y0..y1 {
            for x in 0..64usize {
                let i = (y * 64 + x) * 3;
                rgb[i] = 140;
                rgb[i + 1] = 130;
                rgb[i + 2] = 150;
            }
        }
        let p = dir.path().join(format!("mixed-{f}.ppm"));
        write_ppm(&p, 64, 48, &rgb);
        mixed_ppms.push(p);
    }
    let mixed_mp4 = dir.path().join("mixed_aspect.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&mixed_ppms),
                "output": mixed_mp4.display().to_string(),
                "min_region_area": 100_000,
                "ticker_min_rows": 100,
                "intermittent_min_frames": 100,
                "video_bitrate_kbps": 3000,
            })
            .to_string(),
        ],
    );
    let mixed_det = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({ "source": mixed_mp4.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(mixed_det["mixed_aspect"], true, "{mixed_det}");
    assert_eq!(mixed_det["cropped"], false, "{mixed_det}");
    assert_eq!(mixed_det["crop_height"], 48, "{mixed_det}");
}

#[test]
fn fps_override_synchronizes_or_refuses_audio_bearing_media_and_verifies_av_duration() {
    let dir = ScratchDir::new("fps-audio-sync");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // Build a 10-frame 25 fps (400 ms) 2-track audio-bearing MP4.
    let mut ppms = Vec::new();
    for f in 0..10usize {
        let mut rgb = vec![0u8; 64 * 48 * 3];
        for y in 8..40usize {
            for x in 0..64usize {
                let i = (y * 64 + x) * 3;
                rgb[i] = (80 + (x + f * 9) % 140) as u8;
                rgb[i + 1] = (120 + (y + f * 5) % 100) as u8;
                rgb[i + 2] = 150;
            }
        }
        let p = dir.path().join(format!("sync-{f}.ppm"));
        write_ppm(&p, 64, 48, &rgb);
        ppms.push(p);
    }
    let video_only = dir.path().join("v_only.mkv");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frame_strings(&ppms),
                "fps": 25,
                "output": video_only.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 2500,
            })
            .to_string(),
        ],
    );
    let seed_mkv = dir.path().join("seed_25fps.mkv");
    build_two_track_mkv_from_video_mkv(&video_only, &seed_mkv);
    let src_25_mp4 = dir.path().join("src_25fps.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": seed_mkv.display().to_string(),
                "output": src_25_mp4.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 2500,
            })
            .to_string(),
        ],
    );
    let base_sync = disc_library::media_pipeline::audio_sync::analyze_mp4_sync(&src_25_mp4).unwrap();
    assert_eq!(base_sync.video_frames, 10);
    assert_eq!(base_sync.video_duration_ms, 400);

    // 1. Default conform_cfr at fps=50: doubles frame count to 20, preserves 400 ms duration and audio sync!
    let conform_out = dir.path().join("conform_50fps.mp4");
    let conform_rep = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": src_25_mp4.display().to_string(),
                "output": conform_out.display().to_string(),
                "fps": 50,
            })
            .to_string(),
        ],
    );
    assert_eq!(conform_rep["fps_sync"], "conform_cfr");
    assert_eq!(conform_rep["export"]["output_frames"], 20);
    assert_eq!(conform_rep["video_duration_ms"], 400);
    let conform_sync = disc_library::media_pipeline::audio_sync::analyze_mp4_sync(&conform_out).unwrap();
    assert_eq!(conform_sync.video_frames, 20);
    assert_eq!(conform_sync.video_duration_ms, 400);
    for track in &conform_sync.audio_tracks {
        assert!(
            track.delta_vs_video_ms.abs() <= 60,
            "conform_cfr track {} drifted: {} ms",
            track.track_index,
            track.delta_vs_video_ms
        );
    }

    // 2. Explicit retime_audio at fps=50: keeps 10 frames (200 ms) AND retimes BOTH audio tracks to ~200 ms!
    let retime_out = dir.path().join("retime_50fps.mp4");
    let retime_rep = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": src_25_mp4.display().to_string(),
                "output": retime_out.display().to_string(),
                "fps": 50,
                "fps_sync": "retime_audio",
            })
            .to_string(),
        ],
    );
    assert_eq!(retime_rep["fps_sync"], "retime_audio");
    assert_eq!(retime_rep["export"]["output_frames"], 10);
    assert_eq!(retime_rep["video_duration_ms"], 200);
    let retime_sync = disc_library::media_pipeline::audio_sync::analyze_mp4_sync(&retime_out).unwrap();
    assert_eq!(retime_sync.video_frames, 10);
    assert_eq!(retime_sync.video_duration_ms, 200);
    assert_eq!(retime_sync.audio_tracks.len(), 2);
    for track in &retime_sync.audio_tracks {
        assert!(
            track.delta_vs_video_ms.abs() <= 60,
            "retime_audio track {} did not match 200ms video: audio={} ms, delta={} ms",
            track.track_index,
            track.effective_end_ms,
            track.delta_vs_video_ms
        );
    }

    // 3. Strict mode refuses conflicting fps override on audio-bearing media with zero bytes written.
    let strict_out = dir.path().join("strict_50fps.mp4");
    let err = cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": src_25_mp4.display().to_string(),
                "output": strict_out.display().to_string(),
                "fps": 50,
                "fps_sync": "strict",
            })
            .to_string(),
        ],
    );
    assert!(err.contains("fps"), "{err}");
    assert!(!strict_out.exists());

    // 4. Explicit audio_sync_offset_ms shifts audio timing cleanly (+100 ms delay).
    let offset_out = dir.path().join("offset_100ms.mp4");
    let offset_rep = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": src_25_mp4.display().to_string(),
                "output": offset_out.display().to_string(),
                "audio_sync_offset_ms": 100,
            })
            .to_string(),
        ],
    );
    assert_eq!(offset_rep["audio_sync_offset_ms"], 100);
    let offset_sync = disc_library::media_pipeline::audio_sync::analyze_mp4_sync(&offset_out).unwrap();
    assert!(
        offset_sync.audio_tracks[0].effective_end_ms >= base_sync.audio_tracks[0].effective_end_ms + 75,
        "positive +100ms offset must lengthen track: base={} ms, shifted={} ms",
        base_sync.audio_tracks[0].effective_end_ms,
        offset_sync.audio_tracks[0].effective_end_ms
    );
}

#[test]
fn overlay_work_caps_and_r16_memory_budget_modes_enforced() {
    let dir = ScratchDir::new("work-caps-and-r16");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);
    let letterbox = bar_picture(dir.path(), "budget.ppm", 8, 8, 0, 0);

    // 1. Bounded upper limits on ring_margin, inpaint_radius, and inpaint_iterations are refused everywhere.
    for pair in [
        "overlay.ring_margin=65",
        "overlay.inpaint_radius=33",
        "overlay.inpaint_iterations=257",
    ] {
        cli_fail(&data, &["--settings-set", pair]);
    }
    for payload in [
        json!({"action": "detect", "frames": list, "ring_margin": 65}),
        json!({"action": "detect", "frames": list, "inpaint_radius": 33}),
        json!({"action": "detect", "frames": list, "inpaint_iterations": 257}),
    ] {
        cli_fail(&data, &["--overlay-removal", &payload.to_string()]);
    }

    // 2. Under Standard mode with a tight ceiling, oversized working sets are refused truthfully.
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=4096"]);
    let blocked_out = dir.path().join("blocked.mp4");
    let err_ov = cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({"frames": list, "output": blocked_out.display().to_string()}).to_string(),
        ],
    );
    assert!(err_ov.contains("memory budget") || err_ov.contains("ceiling"), "{err_ov}");
    assert!(!blocked_out.exists());

    let err_crop = cli_fail(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({"source": letterbox.display().to_string(), "output": blocked_out.display().to_string()}).to_string(),
        ],
    );
    assert!(err_crop.contains("memory budget") || err_crop.contains("ceiling"), "{err_crop}");
    assert!(!blocked_out.exists());

    // 3. Under YOLO mode (--yolo), software memory budget ceiling is lifted and operations succeed cleanly.
    let yolo_out = dir.path().join("yolo_crop.mp4");
    let yolo_rep = cli_ok(
        &data,
        &[
            "--yolo",
            "--frame-crop",
            "apply",
            &json!({
                "source": letterbox.display().to_string(),
                "output": yolo_out.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_rep["execution"]["resource_mode"], "yolo");
    assert!(yolo_rep["execution"]["memory_ceiling_bytes"].is_null());
    assert!(yolo_out.is_file());
}

#[test]
fn ingest_ready_codecs_rate_control_and_export_profiles_e2e() {
    let dir = ScratchDir::new("ingest-export-matrix");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);

    // Build a 2-track audio-bearing MOV source so audio codecs can be tested too.
    let v_only = dir.path().join("v_only.mkv");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": v_only.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 3000,
            })
            .to_string(),
        ],
    );
    let seed = dir.path().join("seed_audio.mkv");
    build_two_track_mkv_from_video_mkv(&v_only, &seed);

    // 1. VBR 2-pass with explicit target and max bitrate.
    let vbr2 = dir.path().join("vbr2.mp4");
    let r_vbr2 = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": seed.display().to_string(),
                "output": vbr2.display().to_string(),
                "rate_control": "vbr_2pass",
                "video_bitrate_kbps": 2000,
                "video_max_bitrate_kbps": 3200,
                "video_profile": "high",
                "cfr": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(r_vbr2["export"]["rate_control"], "vbr_2pass");
    assert_eq!(r_vbr2["export"]["passes"], 2);
    assert_eq!(r_vbr2["export"]["video_bitrate_kbps"], 2000);
    assert_eq!(r_vbr2["export"]["video_max_bitrate_kbps"], 3200);
    assert_eq!(r_vbr2["export"]["cfr"], true);
    assert_mp4_or_mov(&vbr2, b"isom");

    // Max bitrate lower than target bitrate is refused cleanly.
    let bad_max = dir.path().join("bad_max.mp4");
    cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": seed.display().to_string(),
                "output": bad_max.display().to_string(),
                "rate_control": "vbr_1pass",
                "video_bitrate_kbps": 5000,
                "video_max_bitrate_kbps": 2000,
            })
            .to_string(),
        ],
    );
    assert!(!bad_max.exists());

    // 2. Edit-ready all-intra H.264 mezzanine + 24-bit PCM audio in MOV.
    let mez_mov = dir.path().join("mezzanine.mov");
    let r_mez = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": seed.display().to_string(),
                "output": mez_mov.display().to_string(),
                "export_profile": "edit_mezzanine",
            })
            .to_string(),
        ],
    );
    assert_eq!(r_mez["export"]["video_codec"], "h264_intra");
    assert_eq!(r_mez["export"]["all_intra"], true);
    assert_eq!(r_mez["export"]["keyframe_count"], r_mez["export"]["output_frames"]);
    assert_eq!(r_mez["export"]["audio_codec"], "pcm_s24le");
    assert_mp4_or_mov(&mez_mov, b"qt  ");
    let mez_bytes = fs::read(&mez_mov).unwrap();
    assert!(mez_bytes.windows(4).any(|w| w == b"in24"), "MOV must carry 24-bit PCM in24 atom");

    // 3. Edit-ready all-intra HEVC lossless PCM-CU mezzanine in MP4, MOV, and MKV.
    let hevc_mp4 = dir.path().join("archival.mp4");
    let r_hevc = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": seed.display().to_string(),
                "output": hevc_mp4.display().to_string(),
                "video_codec": "hevc_intra",
                "audio_codec": "aac",
            })
            .to_string(),
        ],
    );
    assert_eq!(r_hevc["export"]["video_codec"], "hevc_intra");
    assert_eq!(r_hevc["export"]["all_intra"], true);
    let hevc_bytes = fs::read(&hevc_mp4).unwrap();
    assert!(hevc_bytes.windows(4).any(|w| w == b"hvc1"), "MP4 must carry hvc1 entry");
    assert!(hevc_bytes.windows(4).any(|w| w == b"hvcC"), "MP4 must carry hvcC config");

    // HEVC intra + 16-bit PCM in MKV.
    let hevc_mkv = dir.path().join("archival.mkv");
    let r_mkv = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": seed.display().to_string(),
                "output": hevc_mkv.display().to_string(),
                "video_codec": "hevc_intra",
                "audio_codec": "pcm_s16le",
            })
            .to_string(),
        ],
    );
    assert_eq!(r_mkv["export"]["video_codec"], "hevc_intra");
    assert_eq!(r_mkv["export"]["audio_codec"], "pcm_s16le");
    let mkv_bytes = fs::read(&hevc_mkv).unwrap();
    assert!(mkv_bytes.windows(16).any(|w| w == b"V_MPEGH/ISO/HEVC"));
    assert!(mkv_bytes.windows(13).any(|w| w == b"A_PCM/INT/LIT"));

    // PCM audio in MP4 is refused cleanly.
    let bad_pcm_mp4 = dir.path().join("bad_pcm.mp4");
    cli_fail(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": seed.display().to_string(),
                "output": bad_pcm_mp4.display().to_string(),
                "audio_codec": "pcm_s24le",
            })
            .to_string(),
        ],
    );
    assert!(!bad_pcm_mp4.exists());

    // 4. CBR, CQP, and CRF rate control modes all produce valid MP4 outputs.
    for (rc, extra) in [
        ("cbr", json!({"video_bitrate_kbps": 3000})),
        ("cqp", json!({"qp_crf": 20})),
        ("crf", json!({"qp_crf": 22, "video_max_bitrate_kbps": 4000})),
    ] {
        let out = dir.path().join(format!("rc_{rc}.mp4"));
        let mut req = json!({
            "source": seed.display().to_string(),
            "output": out.display().to_string(),
            "rate_control": rc,
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let rep = cli_ok(&data, &["--frame-crop", "apply", &req.to_string()]);
        assert_eq!(rep["export"]["rate_control"], rc);
        assert_mp4_or_mov(&out, b"isom");
    }
}

#[test]
fn legacy_studio_json_migrates_to_frame_crop_and_scoped_failures_stay_isolated() {
    let dir = ScratchDir::new("r15-migration-isolation");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(dir.path(), "mig.ppm", 8, 8, 0, 0);

    // Persisted legacy studio.json with obsolete key migrates cleanly to frame_crop on read
    // and never writes the obsolete key back.
    let legacy_alias = disc_library::settings_registry::legacy_migration_alias_for("frame_crop")
        .expect("bounded legacy migration alias must exist for frame_crop");
    let legacy_path = data.join("studio.json");
    let mut legacy_overrides = serde_json::Map::new();
    legacy_overrides.insert(legacy_alias.to_owned(), json!(r#"{"min_bar":10}"#));
    fs::write(
        &legacy_path,
        json!({
            "capture_mode": "advanced",
            "overrides": legacy_overrides
        })
        .to_string(),
    )
    .unwrap();
    let migrated = disc_library::settings_registry::SettingsRegistry::load_file(&legacy_path)
        .expect("legacy studio.json must migrate cleanly");
    assert_eq!(migrated.get_text("frame_crop").unwrap(), r#"{"min_bar":10}"#);
    assert!(!migrated.to_json_string().contains(legacy_alias));

    // Artifact-free ordinary execution followed by scoped failure leaves unrelated workflows healthy.
    let server = Harness::start(&data);
    let tools = server.tools();
    assert!(tools.iter().any(|t| t["name"] == "frame_crop"));
    assert!(!tools.iter().any(|t| t["name"] == legacy_alias));

    let ordinary = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string(), "min_bar": 2}),
    );
    assert_eq!(ordinary["kind"], "letterbox");

    // Legitimate scoped failure must stay local.
    server.fails(
        "frame_crop",
        json!({"action": "apply", "source": letterbox.display().to_string(), "output": dir.path().join("bad.avi").display().to_string()}),
    );

    // Unrelated workflow (memory_budget) and subsequent frame_crop stay 100% healthy.
    let budget = server.ok("memory_budget", json!({"action": "status"}));
    assert!(budget.get("mode").is_some(), "{budget}");
    let after = server.ok(
        "frame_crop",
        json!({"action": "detect", "source": letterbox.display().to_string(), "min_bar": 2}),
    );
    assert_eq!(after["kind"], "letterbox");
}

#[test]
fn matroska_preflight_memory_guard_and_decoded_pcm_accounting() {
    let dir = ScratchDir::new("mkv-preflight-pcm");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);

    // Create a multi-frame Matroska clip carrying two real AAC audio tracks.
    let v_only = dir.path().join("v_only.mkv");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": v_only.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 2500,
            })
            .to_string(),
        ],
    );
    let mkv_with_audio = dir.path().join("seed_two_audio.mkv");
    build_two_track_mkv_from_video_mkv(&v_only, &mkv_with_audio);

    // Set a tight Standard ceiling (4 KiB): preflight MUST refuse the MKV BEFORE decode.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            "configure",
            &json!({"mode": "standard", "ceiling_bytes": 4096}).to_string(),
        ],
    );
    let refused_out = dir.path().join("refused_mkv.mkv");
    let err = cli_fail(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": mkv_with_audio.display().to_string(),
                "output": refused_out.display().to_string(),
                "audio_codec": "pcm_s16le",
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("budget")
            || err.to_ascii_lowercase().contains("ceiling")
            || err.to_ascii_lowercase().contains("memory"),
        "expected preflight budget refusal, got: {err}"
    );
    assert!(!refused_out.exists(), "refused MKV run must not write partial output");

    // In YOLO mode the exact same MKV + PCM decode runs to completion and reports
    // decoded audio PCM residency in execution telemetry.
    let yolo_out = dir.path().join("yolo_pcm.mkv");
    let rep = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "yolo",
            "--frame-crop",
            "apply",
            &json!({
                "source": mkv_with_audio.display().to_string(),
                "output": yolo_out.display().to_string(),
                "audio_codec": "pcm_s16le",
            })
            .to_string(),
        ],
    );
    assert!(yolo_out.is_file());
    assert_eq!(rep["execution"]["resource_mode"], "yolo");
    let decoded_audio_bytes = rep["execution"]["decoded_audio_bytes"].as_u64().unwrap_or(0);
    let reserved_bytes = rep["execution"]["reserved_bytes"].as_u64().unwrap_or(0);
    assert!(
        decoded_audio_bytes > 0,
        "decoded PCM audio bytes must be accounted in execution report: {rep}"
    );
    assert!(
        reserved_bytes >= decoded_audio_bytes,
        "reserved_bytes ({reserved_bytes}) must cover decoded_audio_bytes ({decoded_audio_bytes})"
    );
}

#[test]
fn hevc_intra_real_rate_control_modes_and_quantization_e2e() {
    let dir = ScratchDir::new("hevc-intra-rc");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(dir.path());
    let list = frame_strings(&frames);

    let seed = dir.path().join("hevc_seed.mp4");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": list,
                "output": seed.display().to_string(),
                "min_region_area": 100_000,
                "video_bitrate_kbps": 3000,
            })
            .to_string(),
        ],
    );

    // Low QP vs high QP under CQP MUST produce strictly different bitstream sizes
    // (proving genuine quantized CABAC transform coding, not constant-size I_PCM).
    let hevc_q8 = dir.path().join("hevc_cqp8.mp4");
    let r_q8 = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": seed.display().to_string(),
                "output": hevc_q8.display().to_string(),
                "video_codec": "hevc_intra",
                "rate_control": "cqp",
                "qp_crf": 8,
            })
            .to_string(),
        ],
    );
    let hevc_q44 = dir.path().join("hevc_cqp44.mp4");
    let r_q44 = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": seed.display().to_string(),
                "output": hevc_q44.display().to_string(),
                "video_codec": "hevc_intra",
                "rate_control": "cqp",
                "qp_crf": 44,
            })
            .to_string(),
        ],
    );
    let size_q8 = fs::metadata(&hevc_q8).unwrap().len();
    let size_q44 = fs::metadata(&hevc_q44).unwrap().len();
    assert_eq!(r_q8["export"]["video_codec"], "hevc_intra");
    assert_eq!(r_q8["export"]["rate_control"], "cqp");
    assert_eq!(r_q44["export"]["rate_control"], "cqp");
    assert!(
        size_q44 < size_q8,
        "HEVC CQP 44 ({size_q44} bytes) must be strictly smaller than CQP 8 ({size_q8} bytes)"
    );

    // Round-trip re-read of the quantized HEVC MP4 through frame_crop detect proves
    // our pure-Rust HEVC decoder parses the quantized CABAC bitstream cleanly.
    let probe = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": hevc_q8.display().to_string()}).to_string(),
        ],
    );
    assert!(probe["frames"].as_u64().unwrap_or(0) >= 1, "{probe}");

    // Verify vbr_2pass (2 passes), cbr, crf, and lossless all succeed on hevc_intra.
    for (rc, extra, expect_passes) in [
        ("vbr_2pass", json!({"video_bitrate_kbps": 1500, "video_max_bitrate_kbps": 2500}), 2u64),
        ("cbr", json!({"video_bitrate_kbps": 1800}), 1u64),
        ("crf", json!({"qp_crf": 24, "video_max_bitrate_kbps": 3000}), 1u64),
        ("lossless", json!({}), 1u64),
    ] {
        let out = dir.path().join(format!("hevc_{rc}.mp4"));
        let mut req = json!({
            "source": seed.display().to_string(),
            "output": out.display().to_string(),
            "video_codec": "hevc_intra",
            "rate_control": rc,
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let rep = cli_ok(&data, &["--frame-crop", "apply", &req.to_string()]);
        assert_eq!(rep["export"]["video_codec"], "hevc_intra");
        assert_eq!(rep["export"]["rate_control"], rc);
        assert_eq!(rep["export"]["passes"], expect_passes);
        let out_bytes = fs::read(&out).unwrap();
        assert_eq!(&out_bytes[4..8], b"ftyp");
        assert_eq!(&out_bytes[8..12], b"isom");
        assert!(out_bytes.windows(4).any(|w| w == b"hvc1"), "HEVC MP4 must carry hvc1 entry");
    }
}

#[test]
fn ten_bit_422_prores_and_v210_mezzanine_e2e_and_strict_refusals() {
    let dir = ScratchDir::new("mezzanine-10bit-422");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(dir.path(), "lb10.ppm", 8, 8, 0, 0);

    // ProRes 422 (apcn), ProRes 422 HQ (apch), and uncompressed 10-bit 4:2:2 (v210) in MOV & MKV.
    for (profile, codec, mov_fourcc, mkv_codec_id) in [
        ("prores_422", "prores_422", b"apcn", b"V_PRORES".as_slice()),
        ("prores_422_hq", "prores_422_hq", b"apch", b"V_PRORES".as_slice()),
        ("uncompressed_10bit", "v210", b"v210", b"V_UNCOMPRESSED".as_slice()),
    ] {
        let out_mov = dir.path().join(format!("{profile}.mov"));
        let rep_mov = cli_ok(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": letterbox.display().to_string(),
                    "output": out_mov.display().to_string(),
                    "export_profile": profile,
                })
                .to_string(),
            ],
        );
        assert_eq!(rep_mov["export"]["video_codec"], codec);
        assert_eq!(rep_mov["export"]["pixel_format"], "yuv422p10le");
        assert_eq!(rep_mov["export"]["bit_depth"], 10);
        assert_eq!(rep_mov["export"]["chroma_subsampling"], "4:2:2");
        assert_eq!(rep_mov["export"]["all_intra"], true);
        let mov_bytes = fs::read(&out_mov).unwrap();
        assert!(mov_bytes.len() > 64, "MOV container carries real payload");
        assert_eq!(&mov_bytes[4..8], b"ftyp", "MOV starts with ftyp box");
        assert_eq!(&mov_bytes[8..12], b"qt  ", "MOV carries QuickTime brand");
        assert!(
            mov_bytes.windows(4).any(|w| w == mov_fourcc),
            "MOV for {profile} must carry {:?} FourCC",
            std::str::from_utf8(mov_fourcc)
        );

        // Round-trip re-read of the generated 10-bit 4:2:2 MOV through frame_crop detect.
        let reread = cli_ok(
            &data,
            &[
                "--frame-crop",
                "detect",
                &json!({"source": out_mov.display().to_string()}).to_string(),
            ],
        );
        assert_eq!(reread["frames"], 1);
        assert!(reread["source_width"].as_u64().unwrap_or(0) >= 16);

        let out_mkv = dir.path().join(format!("{profile}.mkv"));
        let rep_mkv = cli_ok(
            &data,
            &[
                "--frame-crop",
                "apply",
                &json!({
                    "source": letterbox.display().to_string(),
                    "output": out_mkv.display().to_string(),
                    "export_profile": profile,
                })
                .to_string(),
            ],
        );
        assert_eq!(rep_mkv["export"]["video_codec"], codec);
        assert_eq!(rep_mkv["export"]["pixel_format"], "yuv422p10le");
        assert_eq!(rep_mkv["export"]["bit_depth"], 10);
        let mkv_bytes = fs::read(&out_mkv).unwrap();
        assert!(
            mkv_bytes.windows(mkv_codec_id.len()).any(|w| w == mkv_codec_id),
            "MKV for {profile} must carry {:?}",
            std::str::from_utf8(mkv_codec_id)
        );
    }

    // Strict refusals for incompatible (codec, container, pixel_format, rate_control) combinations.
    for (tag, ext, extra) in [
        ("v210_mp4", "mp4", json!({"video_codec": "v210", "rate_control": "lossless"})),
        ("prores_mp4", "mp4", json!({"video_codec": "prores_422"})),
        ("v210_vbr2", "mov", json!({"video_codec": "v210", "rate_control": "vbr_2pass"})),
        ("prores_420", "mov", json!({"video_codec": "prores_422", "pixel_format": "yuv420p"})),
        ("h264_10bit", "mov", json!({"video_codec": "h264", "pixel_format": "yuv422p10le"})),
        ("h264_lossless", "mp4", json!({"video_codec": "h264", "rate_control": "lossless"})),
    ] {
        let bad_out = dir.path().join(format!("refuse_{tag}.{ext}"));
        let mut req = json!({
            "source": letterbox.display().to_string(),
            "output": bad_out.display().to_string(),
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        cli_fail(&data, &["--frame-crop", "apply", &req.to_string()]);
        assert!(!bad_out.exists(), "refused {tag} must not leave partial file");
    }
}

#[test]
fn radio_podcast_cli_mcp_parallel_icy_wishlist_and_rss_e2e() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    let dir = ScratchDir::new("radio-podcast-e2e");
    let data = dir.path().join("data");
    let out_dir = dir.path().join("recordings");
    fs::create_dir_all(&data).unwrap();

    // 1. Local loopback ICY radio server emitting two tracks separated by inline StreamTitle.
    let icy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let icy_addr = icy_listener.local_addr().unwrap();
    let icy_server = thread::spawn(move || {
        if let Ok((mut stream, _)) = icy_listener.accept() {
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let metaint = 512usize;
            let mut body = Vec::new();
            let push_meta = |dst: &mut Vec<u8>, s: &str| {
                let mut b = s.as_bytes().to_vec();
                while b.len() % 16 != 0 {
                    b.push(0);
                }
                dst.push((b.len() / 16) as u8);
                dst.extend_from_slice(&b);
            };
            body.extend_from_slice(&vec![0xFFu8; metaint]);
            push_meta(&mut body, "StreamTitle='Miles Davis - So What';");
            body.extend_from_slice(&vec![0xAAu8; metaint]);
            push_meta(&mut body, "StreamTitle='Other Artist - Skip Me';");
            body.extend_from_slice(&vec![0xBBu8; metaint]);
            push_meta(&mut body, "");
            body.extend_from_slice(&vec![0xCCu8; metaint]);
            let resp = format!(
                "ICY 200 OK\r\nicy-name:Test Jazz FM\r\nicy-genre:Jazz\r\nicy-br:192\r\ncontent-type:audio/mpeg\r\nicy-metaint:{metaint}\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    // 2. Closed port to prove per-station error isolation in parallel capture.
    let dead_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_port = dead_listener.local_addr().unwrap().port();
    drop(dead_listener);

    // 3. Local loopback RSS podcast + MP3 episode HTTP server.
    let rss_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let rss_addr = rss_listener.local_addr().unwrap();
    let rss_server = thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((mut stream, _)) = rss_listener.accept() {
                let mut req = [0u8; 2048];
                let n = stream.read(&mut req).unwrap_or(0);
                let head = String::from_utf8_lossy(&req[..n]);
                if head.contains("GET /ep1.mp3") {
                    let payload = vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(64);
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&payload);
                } else {
                    let xml = format!(
                        "<rss><channel><title>Studio Tech</title><author>Host</author><item><title>Episode One</title><guid>ep-001</guid><enclosure url=\"http://{rss_addr}/ep1.mp3\" type=\"audio/mpeg\" length=\"256\"/></item></channel></rss>"
                    );
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        xml.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(xml.as_bytes());
                }
            }
        }
    });

    // CLI station + wishlist registration + parallel capture with error isolation.
    cli_ok(
        &data,
        &[
            "--radio-podcast",
            "station_add",
            &json!({
                "id": "jazz-live",
                "name": "Test Jazz FM",
                "url": format!("http://{icy_addr}/stream"),
                "genre": "Jazz",
            })
            .to_string(),
        ],
    );
    cli_ok(
        &data,
        &[
            "--radio-podcast",
            "station_add",
            &json!({
                "id": "dead-station",
                "name": "Offline Station",
                "url": format!("http://127.0.0.1:{dead_port}/offline"),
            })
            .to_string(),
        ],
    );
    cli_ok(
        &data,
        &[
            "--radio-podcast",
            "wishlist_add",
            &json!({"artist": "Miles Davis", "title": "So What"}).to_string(),
        ],
    );
    let par = cli_ok(
        &data,
        &[
            "--radio-podcast",
            "record_parallel",
            &json!({
                "output_dir": out_dir.display().to_string(),
                "wishlist_only": true,
                "min_track_bytes": 128,
                "max_bytes": 16384,
                "max_parallel": 2,
                "timeout_seconds": 3,
            })
            .to_string(),
        ],
    );
    assert_eq!(par["stations_attempted"], 2);
    assert_eq!(par["stations_succeeded"], 1);
    assert_eq!(par["stations_failed"], 1);
    assert_eq!(par["total_tracks_saved"], 1);
    let saved_track = &par["reports"][0]["tracks_saved"][0];
    assert_eq!(saved_track["artist"], "Miles Davis");
    assert_eq!(saved_track["title"], "So What");
    let track_bytes = fs::read(saved_track["path"].as_str().unwrap()).unwrap();
    assert!(track_bytes.starts_with(b"ID3"), "saved radio MP3 must carry playback-only ID3v2 tags");

    // MCP Harness parity: radio_podcast tool registered, podcast subscribe + download + dedup,
    // and strict unknown-field refusal.
    let server = Harness::start(&data);
    assert!(
        server.tools().iter().any(|t| t["name"] == "radio_podcast"),
        "radio_podcast must be published in MCP tools/list"
    );
    let sub = server.ok(
        "radio_podcast",
        json!({
            "action": "podcast_subscribe",
            "id": "studio-tech",
            "feed_url": format!("http://{rss_addr}/feed.xml"),
            "timeout_seconds": 5,
        }),
    );
    assert_eq!(sub["podcast"]["episode_count"], 1);

    let dl1 = server.ok(
        "radio_podcast",
        json!({
            "action": "podcast_download",
            "id": "studio-tech",
            "output_dir": out_dir.display().to_string(),
            "timeout_seconds": 5,
        }),
    );
    assert_eq!(dl1["downloaded_count"], 1);
    let ep_path = dl1["episodes"][0]["path"].as_str().unwrap();
    assert!(Path::new(ep_path).is_file());

    // Incremental dedup: second download without overwrite skips already-downloaded GUID.
    let dl2 = server.ok(
        "radio_podcast",
        json!({
            "action": "podcast_download",
            "id": "studio-tech",
            "output_dir": out_dir.display().to_string(),
            "timeout_seconds": 5,
        }),
    );
    assert_eq!(dl2["downloaded_count"], 0);

    // Unknown field is strictly refused.
    server.fails("radio_podcast", json!({"action": "status", "bogus": 1}));

    let _ = icy_server.join();
    let _ = rss_server.join();
}

#[test]
fn ten_bit_v210_preserves_native_10bit_code_values_through_crop_and_overlay_removal_e2e() {
    use disc_library::media_pipeline::mezzanine::{
        decode_v210_frame, encode_v210_frame, Yuv422p10Frame,
    };
    use disc_library::media_pipeline::mp4::{self, Mp4Writer};
    use disc_library::media_pipeline::types::MediaTags;

    let dir = ScratchDir::new("ten-bit-precision-e2e");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // Build a 48x48 10-bit 4:2:2 v210 QuickTime MOV with 8-px black letterbox
    // bars (Y=64) top & bottom, and 4 adjacent 10-bit luma shades (512, 513,
    // 514, 515) in the active region that ALL collapse to identical 8-bit 128
    // if truncated through an 8-bit RGB24 working surface!
    let (w, h) = (48usize, 48usize);
    let src_mov = dir.path().join("src_10bit_v210.mov");
    {
        let mut writer = Mp4Writer::create(&src_mov, w as u32, h as u32, 24, &MediaTags::default(), &[])
            .expect("create v210 mov");
        writer.set_picture_rate(24, 1).unwrap();
        writer.set_video_codec(*b"v210", *b"    ", Vec::new());
        for fi in 0..3usize {
            let mut y = vec![64u16; w * h];
            let cb = vec![512u16; (w / 2) * h];
            let cr = vec![512u16; (w / 2) * h];
            for py in 8..40 {
                for px in 0..w {
                    // Preserve exact 10-bit adjacent ramp [512, 513, 514, 515] in rows 16..32,
                    // plus moving content elsewhere so overlay detection does not flag active rows.
                    let val = if (16..24).contains(&py) && (8..12).contains(&px) {
                        512 + (px - 8) as u16
                    } else {
                        ((200 + ((px * 9 + py * 7 + fi * 43) % 600)) as u16).clamp(120, 900)
                    };
                    y[py * w + px] = val;
                }
            }
            let frame = Yuv422p10Frame {
                width: w,
                height: h,
                y,
                cb,
                cr,
            };
            let sample = encode_v210_frame(&frame).unwrap();
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }

    // 1. Frame crop apply -> v210 MOV must preserve 10-bit precision end-to-end!
    let cropped_mov = dir.path().join("cropped_10bit.mov");
    let crop_rep = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": src_mov.display().to_string(),
                "output": cropped_mov.display().to_string(),
                "export_profile": "uncompressed_10bit",
                "accepted_crop": "0,8,48,32",
                "repair_passes": 0
            })
            .to_string(),
        ],
    );
    assert_eq!(crop_rep["export"]["video_codec"], "v210");
    assert_eq!(crop_rep["export"]["bit_depth"], 10);
    assert_eq!(crop_rep["export"]["source_bit_depth"], 10);
    assert_eq!(crop_rep["export"]["working_bit_depth"], 10);
    assert_eq!(crop_rep["export"]["precision_preserved"], true);

    let out_tracks = mp4::read_tracks(&cropped_mov).unwrap();
    let vtrack = out_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vtrack.codec, "v210");
    assert_eq!((vtrack.width, vtrack.height), (48, 32));
    let mut f = fs::File::open(&cropped_mov).unwrap();
    let sample0 = mp4::read_sample(&mut f, vtrack, 0).unwrap();
    let decoded = decode_v210_frame(&sample0, 48, 32).unwrap();
    // Row 16 in source is row 8 after y0=8 crop; pixels x=8..12 must be BIT-EXACT [512, 513, 514, 515]!
    let preserved: Vec<u16> = (8..12).map(|x| decoded.y[8 * 48 + x]).collect();
    assert_eq!(
        preserved,
        vec![512, 513, 514, 515],
        "10-bit frame_crop export collapsed 10-bit luma shades through 8-bit!"
    );

    // 2. Overlay removal -> v210 MOV must also preserve exact 10-bit unmasked pixels!
    let overlay_out = dir.path().join("overlay_10bit.mov");
    let ov_rep = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "source": src_mov.display().to_string(),
                "output": overlay_out.display().to_string(),
                "export_profile": "uncompressed_10bit",
                "repair_passes": 1
            })
            .to_string(),
        ],
    );
    assert_eq!(ov_rep["export"]["source_bit_depth"], 10);
    assert_eq!(ov_rep["export"]["working_bit_depth"], 10);
    assert_eq!(ov_rep["export"]["precision_preserved"], true);
    let ov_tracks = mp4::read_tracks(&overlay_out).unwrap();
    let ov_v = ov_tracks.iter().find(|t| t.is_video()).unwrap();
    let mut of = fs::File::open(&overlay_out).unwrap();
    let ov_s0 = mp4::read_sample(&mut of, ov_v, 0).unwrap();
    let ov_dec = decode_v210_frame(&ov_s0, 48, 48).unwrap();
    let ov_preserved: Vec<u16> = (8..12).map(|x| ov_dec.y[16 * 48 + x]).collect();
    assert_eq!(
        ov_preserved,
        vec![512, 513, 514, 515],
        "10-bit overlay_removal export must preserve exact 10-bit code values"
    );
}

#[test]
fn frame_crop_measured_accelerator_receipt_recursive_repair_learning_and_scoped_isolation_e2e() {
    let dir = ScratchDir::new("accel-repair-learning-e2e");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // Create a 64x64 P6 PPM with 8-px black letterbox top/bottom so GPU/SIMD dispatch (>=4096 px) fires.
    let src_ppm = dir.path().join("letterbox_64x64.ppm");
    let mut ppm = b"P6\n64 64\n255\n".to_vec();
    for y in 0..64usize {
        for _x in 0..64usize {
            if (8..56).contains(&y) {
                ppm.extend_from_slice(&[180, 140, 100]);
            } else {
                ppm.extend_from_slice(&[0, 0, 0]);
            }
        }
    }
    fs::write(&src_ppm, &ppm).unwrap();

    // 1. Ordinary artifact-free detect run: verifies real measured compute receipt + recursive repair block.
    let det1 = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": src_ppm.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(det1["y"], 8);
    assert_eq!(det1["crop_height"], 48);
    assert!(det1["execution"]["engine"].as_str().is_some());
    assert!(det1["execution"]["simd_isa"].as_str().is_some());
    assert_eq!(det1["execution"]["gpu_attempted"], true);
    assert!(det1["execution"]["residency_bytes"].as_u64().unwrap() > 0);
    assert_eq!(det1["recursive_repair"]["domain"], "frame_crop");
    assert_eq!(det1["recursive_repair"]["ai_critic"], "provider not configured");

    // 2. Apply user correction via accepted_crop -> persists into global recursive_learning_memory.json.
    let out_ppm = dir.path().join("cropped_user.ppm");
    let app = cli_ok(
        &data,
        &[
            "--frame-crop",
            "apply",
            &json!({
                "source": src_ppm.display().to_string(),
                "output": out_ppm.display().to_string(),
                "accepted_crop": "2,8,60,48"
            })
            .to_string(),
        ],
    );
    assert_eq!(app["recursive_repair"]["learning_recorded"], true);
    assert!(data.join("recursive_learning_memory.json").is_file());

    // 3. Subsequent detect on matching source signature automatically queries global learned prior.
    let det2 = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": src_ppm.display().to_string()}).to_string(),
        ],
    );
    assert!(
        det2["recursive_repair"]["memory_entries"].as_u64().unwrap() >= 1,
        "global learning memory must persist across runs: {det2}"
    );

    // 4. Scoped failure isolation (closure-gate eradication): a bad path fails locally
    //    without degrading backend readiness or breaking subsequent ordinary execution.
    let missing_err = cli_fail(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": dir.path().join("nonexistent.ppm").display().to_string()}).to_string(),
        ],
    );
    assert!(!missing_err.trim().is_empty());
    let det3 = cli_ok(
        &data,
        &[
            "--frame-crop",
            "detect",
            &json!({"source": src_ppm.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(det3["crop_width"].as_u64().unwrap() > 0, true);
}

#[test]
fn radio_podcast_audials_parity_yolo_uncapped_catalog_timers_and_history_e2e() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    let dir = ScratchDir::new("radio-audials-yolo-e2e");
    let data = dir.path().join("data");
    let out_dir = dir.path().join("recordings");
    fs::create_dir_all(&data).unwrap();

    let icy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let icy_addr = icy_listener.local_addr().unwrap();
    let icy_server = thread::spawn(move || {
        if let Ok((mut stream, _)) = icy_listener.accept() {
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let metaint = 512usize;
            let mut body = Vec::new();
            let push_meta = |dst: &mut Vec<u8>, s: &str| {
                let mut b = s.as_bytes().to_vec();
                while b.len() % 16 != 0 {
                    b.push(0);
                }
                dst.push((b.len() / 16) as u8);
                dst.extend_from_slice(&b);
            };
            body.extend_from_slice(&vec![0xFFu8; metaint]);
            push_meta(&mut body, "StreamTitle='Bill Evans - Autumn Leaves';");
            body.extend_from_slice(&vec![0xAAu8; metaint]);
            push_meta(&mut body, "StreamTitle='Chet Baker - Almost Blue';");
            body.extend_from_slice(&vec![0xBBu8; metaint]);
            push_meta(&mut body, "StreamTitle='Bill Evans - Autumn Leaves';");
            body.extend_from_slice(&vec![0xCCu8; metaint]);
            let resp = format!(
                "ICY 200 OK\r\nicy-name:Night Jazz\r\nicy-genre:Jazz\r\nicy-br:320\r\ncontent-type:audio/mpeg\r\nicy-metaint:{metaint}\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    // Import catalog, mark favorite, search catalog.
    let catalog = json!([
        {
            "id": "night-jazz",
            "name": "Night Jazz",
            "url": format!("http://{icy_addr}/live"),
            "genre": "Jazz",
            "bitrate_kbps": 320,
            "country": "US",
            "language": "English",
            "format": "mp3"
        }
    ])
    .to_string();
    cli_ok(
        &data,
        &[
            "--yolo",
            "--radio-podcast",
            "station_catalog_import",
            &json!({"catalog_text": catalog}).to_string(),
        ],
    );
    cli_ok(
        &data,
        &[
            "--yolo",
            "--radio-podcast",
            "station_favorite",
            &json!({"id": "night-jazz", "favorite": true}).to_string(),
        ],
    );
    let found = cli_ok(
        &data,
        &[
            "--yolo",
            "--radio-podcast",
            "station_search",
            &json!({"genre": "Jazz", "country": "US", "min_bitrate_kbps": 256, "favorites_only": true}).to_string(),
        ],
    );
    assert_eq!(found["match_count"], 1);

    // Schedule recording timer with duplicate skip and run uncapped (max_bytes: 0) in YOLO mode.
    cli_ok(
        &data,
        &[
            "--yolo",
            "--radio-podcast",
            "timer_add",
            &json!({
                "id": "t1",
                "station_id": "night-jazz",
                "start_epoch_secs": 1_700_000_000u64,
                "duration_secs": 15,
                "repeat": "daily",
                "skip_duplicates": true
            })
            .to_string(),
        ],
    );
    let due = cli_ok(
        &data,
        &[
            "--yolo",
            "--radio-podcast",
            "timer_run_due",
            &json!({
                "now_epoch_secs": 1_700_000_010u64,
                "output_dir": out_dir.display().to_string(),
                "min_track_bytes": 128,
                "max_bytes": 0
            })
            .to_string(),
        ],
    );
    assert_eq!(due["executed_count"], 1);
    let rep = &due["executed"][0]["report"];
    assert_eq!(rep["uncapped_streaming"], true);
    assert_eq!(rep["tracks_saved"].as_array().unwrap().len(), 2);
    assert_eq!(rep["tracks_skipped_duplicate"], 1);

    // Verify song history and export.
    let hist = cli_ok(
        &data,
        &[
            "--radio-podcast",
            "song_history",
            &json!({"station_id": "night-jazz", "saved_only": true}).to_string(),
        ],
    );
    assert_eq!(hist["entry_count"], 2);
    let csv_out = dir.path().join("songs.csv");
    let exported = cli_ok(
        &data,
        &[
            "--radio-podcast",
            "song_history_export",
            &json!({"output": csv_out.display().to_string(), "format": "csv", "saved_only": true})
                .to_string(),
        ],
    );
    assert_eq!(exported["entry_count"], 2);
    assert!(fs::read_to_string(&csv_out).unwrap().contains("Bill Evans"));

    let _ = icy_server.join();
}
