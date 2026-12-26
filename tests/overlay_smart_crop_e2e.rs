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
    assert!(report.get("proposed_crop").is_none());

    // A reviewed adjustment is rechecked against this picture and the
    // caller's limit even if it came from a previous detection.
    let adjusted = dir.path().join("accepted.ppm");
    let apply = |bounds: &str| {
        json!({"source": letterbox, "output": adjusted, "accepted_crop": bounds,
               "peer_max_shrink_percent": 25}).to_string()
    };
    for invalid in ["", "2,8,0,32", "0,8,63,32", "0,6,64,32", "0,8,46,32", "0,8,64,32,0"] {
        let err = cli_fail(&data, &["--smart-crop", "apply", &apply(invalid)]);
        assert!(err.contains("accepted_crop"), "{err}");
        assert!(!adjusted.exists());
    }
    cli_ok(&data, &["--smart-crop", "apply", &apply("8,12,48,24")]);
    let (width, height, _) = read_ppm(&adjusted);
    assert_eq!((width, height), (48, 24));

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
fn smart_crop_proposal_obeys_saved_limit_and_needs_explicit_acceptance() {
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
    let detected = cli_ok(&data, &["--smart-crop", "detect", &request]);
    assert_eq!(detected["proposed_crop"], "8,12,48,24", "{detected}");
    peer.join().unwrap();
    let mut apply = json!({"source":picture, "output":dir.path().join("measured.ppm")});
    let measured = cli_ok(&data, &["--smart-crop", "apply", &apply.to_string()]);
    assert_eq!(measured["width"], 64);
    assert_eq!(measured["height"], 32);
    apply["output"] = json!(dir.path().join("accepted.ppm"));
    apply["accepted_crop"] = detected["proposed_crop"].clone();
    let reviewed = cli_ok(&data, &["--smart-crop", "apply", &apply.to_string()]);
    assert_eq!(reviewed["width"], 48);
    assert_eq!(reviewed["height"], 24);
}

#[test]
fn smart_crop_reads_saved_settings_request_overrides_and_layout() {
    let dir = ScratchDir::new("smart-crop-settings");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(dir.path(), "settings.ppm", 8, 8, 0, 0);

    let positional = || cli_ok(&data, &["--smart-crop", letterbox.to_str().unwrap()]);
    let before = positional();
    assert_eq!(before["measured"]["borders"]["top"], 8);
    cli_ok(&data, &["--settings-set", "crop.min_bar=10"]);
    assert_eq!(positional()["measured"]["borders"]["top"], 0);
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
    assert_eq!(cp["accepted_crop"]["type"], "string");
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

    let accepted = dir.path().join("reviewed.ppm");
    let response = server.ok("smart_crop", json!({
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
        "smart_crop",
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
    let duplicated = format!(r#"{{"source":{},"min_bar":1,"min_bar":2}}"#, json!(letterbox));
    cli_fail(&data, &["--smart-crop", "detect", &duplicated]);
    cli_fail(&data, &["--smart-crop", &duplicated]);
    server.fails("smart_crop", json!({"input": duplicated}));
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
    assert!(overlay_fields.contains(&"fps:text"));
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
                "--smart-crop",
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
                "--smart-crop",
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
fn multi_track_audio_preserved_across_mp4_mov_and_mkv_for_overlay_and_smart_crop_e2e() {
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
            // CLI smart_crop apply
            let crop_out = dir.path().join(format!("e2e_crop_{src_ext}_{out_ext}.{out_ext}"));
            let crop_rep = cli_ok(
                &data,
                &[
                    "--smart-crop",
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
            verify_two_tracks(&crop_out, out_ext, &format!("CLI smart_crop {src_ext}->{out_ext}"));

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
        }
    }
}
