//! End-to-end verification of overlay removal and smart crop.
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
            .unwrap_or_else(|| std::env::temp_dir().join("disc-library-overlay-smartcrop"));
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
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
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
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("server failed to start on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("harness-v2.key"))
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
                "clientInfo": {"name": "overlay-smartcrop-harness", "version": "1.0"},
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
            "--smart-crop",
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
fn smart_crop_detects_bars_and_applies_real_cropped_outputs() {
    let dir = ScratchDir::new("smart-crop-apply");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();

    let letterbox = bar_picture(dir.path(), "letterbox.ppm", 8, 8, 0, 0);
    let report = cli_ok(
        &data,
        &[
            "--smart-crop",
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

    let pillarbox = bar_picture(dir.path(), "pillarbox.ppm", 0, 0, 8, 8);
    let report = cli_ok(
        &data,
        &[
            "--smart-crop",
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
            "--smart-crop",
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
            "--smart-crop",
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
            "--smart-crop",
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
                "--smart-crop",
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
                "--smart-crop",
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
fn smart_crop_reads_saved_settings_request_overrides_and_layout() {
    let dir = ScratchDir::new("smart-crop-settings");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(dir.path(), "settings.ppm", 8, 8, 0, 0);

    cli_ok(&data, &["--settings-set", "crop.min_bar=10"]);
    let report = cli_ok(
        &data,
        &[
            "--smart-crop",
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
            "--smart-crop",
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
                "--smart-crop",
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
            "--smart-crop",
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
        .find(|t| t["name"] == "smart_crop")
        .expect("smart_crop in tools/list");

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
    assert_eq!(cp["video_bitrate_kbps"], json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));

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
    let c_direct = server.ok("smart_crop", crop_payload.clone());
    let c_obj = server.ok("smart_crop", json!({"input": crop_payload.clone()}));
    let c_text = server.ok("smart_crop", json!({"input": crop_payload.to_string()}));
    let c_rpc = server.rpc_method("smart_crop", crop_payload.clone());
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
        "smart_crop",
        json!({"input": crop_payload, "action": "detect"}),
    );

    // Runtime settings via MCP `settings_set` affect live calls.
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "10"}));
    let hidden = server.ok(
        "smart_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(hidden["borders"]["top"], 0);
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "1"}));
    let shown = server.ok(
        "smart_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(shown["borders"]["top"], 8);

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
        "smart_crop",
        json!({
            "action": "apply",
            "source": letterbox.display().to_string(),
            "output": bogus.display().to_string(),
        }),
    );
    assert!(error.contains("extension") || error.contains("format"), "{error}");
    assert!(!bogus.exists(), "MCP refusal leaves zero bytes");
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
        ("smart_crop", bad_crop_defaults.as_slice()),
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
            "--smart-crop",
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
        json!({"key": "smart_crop", "value": r#"{"min_bar":10}"#}),
    );
    let hidden_c = server.ok(
        "smart_crop",
        json!({"action": "detect", "source": letterbox.display().to_string()}),
    );
    assert_eq!(hidden_c["kind"], "none");

    // Explicit request fields still outrank saved operation defaults.
    let override_c = server.ok(
        "smart_crop",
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

    // smart_crop invalid payloads: unknown fields, wrong types, null/blank action & optionals.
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
        assert_all_refused("smart_crop", "--smart-crop", payload);
    }

    // Duplicate CLI flags must fail cleanly with exit 1.
    let valid_overlay_json = json!({"frames": list}).to_string();
    let valid_crop_json = json!({"source": letterbox.display().to_string()}).to_string();
    let dup_overlay_action = json!({"action": "detect", "frames": list}).to_string();
    let dup_crop_action = json!({"action": "detect", "source": letterbox.display().to_string()}).to_string();
    let layout_str = layout.display().to_string();
    let letterbox_str = letterbox.display().to_string();
    for bad_cli in [
        vec!["--overlay-removal", "--overlay-removal", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "detect", dup_overlay_action.as_str()],
        vec!["--overlay-removal", "detect", "detect", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "", valid_overlay_json.as_str()],
        vec!["--overlay-removal", "   ", valid_overlay_json.as_str()],
        vec!["--smart-crop", "--smart-crop", valid_crop_json.as_str()],
        vec!["--smart-crop", "detect", dup_crop_action.as_str()],
        vec!["--smart-crop", "detect", "detect", valid_crop_json.as_str()],
        vec!["--smart-crop", "--layout", layout_str.as_str(), "--layout", layout_str.as_str()],
        vec!["--smart-crop", letterbox_str.as_str(), letterbox_str.as_str()],
        vec!["--smart-crop"],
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
        assert_all_refused("smart_crop", "--smart-crop", payload);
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
    assert!(overlay_fields.contains(&"profile:choice:screen_capture|tape_restoration"));
    assert!(overlay_fields.contains(&"video_bitrate_kbps:uint"));

    let crop = &controls["smart_crop"];
    let crop_actions: Vec<&str> = crop["actions"]
        .as_array()
        .expect("smart_crop actions declared")
        .iter()
        .map(|choice| choice.as_str().unwrap())
        .collect();
    assert_eq!(crop_actions, ["detect", "layout", "apply"]);
    let crop_fields: Vec<&str> = crop["fields"]
        .as_array()
        .expect("smart_crop fields declared")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(crop_fields.contains(&"source:path"));
    assert!(crop_fields.contains(&"output:path"));
    assert!(crop_fields.contains(&"min_bar:uint"));
    assert!(crop_fields.contains(&"video_bitrate_kbps:uint"));
}
