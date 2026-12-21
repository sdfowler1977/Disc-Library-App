//! End-to-end ownership of overlay removal and smart crop.
//!
//! Drives the shipped binary through the CLI and the `--serve` RPC surface:
//! real multi-frame pictures with a static corner logo for overlay detection
//! and reconstruction, real letterbox and pillarbox pictures for crop
//! detection and application, every supported output container with genuine
//! container signatures, honest refusal of unsupported extensions with zero
//! bytes written, and settings read at run time from the registry.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join("overlay-smartcrop-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

fn run_cli(data: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("the binary runs")
}

fn cli_ok(data: &Path, args: &[&str]) -> V {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!("{args:?} answered JSON: {e}: {}", String::from_utf8_lossy(&output.stdout))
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

fn write_ppm(path: &Path, width: usize, height: usize, rgb: &[u8]) {
    assert_eq!(rgb.len(), width * height * 3);
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(rgb);
    fs::write(path, bytes).expect("the picture is written");
}

fn read_ppm(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).expect("the picture reads");
    let text = String::from_utf8_lossy(&bytes);
    let mut lines = text.split('\n');
    assert_eq!(lines.next(), Some("P6"), "a binary colour picture");
    let dims: Vec<usize> = lines
        .next()
        .expect("the dimensions line")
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
/// 16x12 logo in the top-left corner at luma 128.
fn write_logo_clip(dir: &Path) -> Vec<PathBuf> {
    let width = 64usize;
    let height = 48usize;
    let mut paths = Vec::new();
    for frame in 0..6usize {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                let v = if (4..16).contains(&x) && (4..16).contains(&y) {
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
        let path = dir.join(format!("logo-{frame}.ppm"));
        write_ppm(&path, width, height, &rgb);
        paths.push(path);
    }
    paths
}

/// A 64x48 picture with coloured content and black bars on the named sides.
fn bar_picture(dir: &Path, name: &str, top: usize, bottom: usize, left: usize, right: usize) -> PathBuf {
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
    let bytes = fs::read(path).expect("the container file exists");
    assert!(bytes.len() > 64, "the container carries a payload");
    assert_eq!(&bytes[4..8], b"ftyp", "the file starts with an ftyp box");
    assert_eq!(&bytes[8..12], brand, "the brand names the requested container");
    let needle = b"avc1";
    assert!(
        bytes.windows(needle.len()).any(|window| window == needle),
        "the container carries a real AVC track"
    );
}

fn assert_mkv(path: &Path) {
    let bytes = fs::read(path).expect("the Matroska file exists");
    assert!(bytes.len() > 32);
    assert_eq!(&bytes[..4], &[0x1a, 0x45, 0xdf, 0xa3], "an EBML header");
}

fn assert_png_size(path: &Path, width: u32, height: u32) {
    let bytes = fs::read(path).expect("the PNG file exists");
    assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((w, h), (width, height), "the PNG carries the cropped picture");
}

fn frames_json(paths: &[PathBuf]) -> String {
    let list: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
    json!({ "frames": list }).to_string()
}

#[test]
fn overlay_detects_static_logo_with_runtime_settings_and_removes_it() {
    let dir = scratch("overlay-detect");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(&dir);

    let report = cli_ok(
        &data,
        &["--overlay-removal", &frames_json(&frames)],
    );
    assert_eq!(report["operation"], "overlay_removal");
    assert_eq!(report["action"], "detect");
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 48);
    let regions = report["regions"].as_array().expect("regions are listed");
    assert!(!regions.is_empty(), "the static corner logo is detected");
    let region = &regions[0];
    assert_eq!(region["kind"], "bug");
    let bounds = &region["bounds"];
    assert!(bounds["x0"].as_u64().unwrap() <= 4);
    assert!(bounds["y0"].as_u64().unwrap() <= 4);
    assert!(bounds["x1"].as_u64().unwrap() >= 15);
    assert!(bounds["y1"].as_u64().unwrap() >= 15);

    // The saved setting is read at run time: raising the minimum area hides
    // the logo, and an explicit request field outranks the saved value.
    cli_ok(&data, &["--settings-set", "overlay.min_region_area=1000"]);
    let hidden = cli_ok(&data, &["--overlay-removal", &frames_json(&frames)]);
    assert_eq!(hidden["region_count"], 0, "the saved minimum hides the logo");
    let shown = cli_ok(
        &data,
        &[
            "--overlay-removal",
            &json!({ "frames": frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(), "min_region_area": 48 }).to_string(),
        ],
    );
    assert!(shown["region_count"].as_u64().unwrap() >= 1, "the request field wins");

    // Remove the overlay to a real MP4 container.
    let output = dir.join("cleaned.mp4");
    let removed = cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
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

    // The container reads back with every frame intact.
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
    assert_eq!(rechecked["region_count"], 0, "the logo is gone from the encoded frames");

    // The frame-writer output is a genuine PPM with the logo filled in.
    let ppm = dir.join("cleaned.ppm");
    cli_ok(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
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
        pixels[logo_pixel],
        128,
        "the static logo pixel is reconstructed from its neighbourhood"
    );

    // An unknown profile is refused before anything is written.
    let invalid = dir.join("invalid.mp4");
    let error = cli_fail(
        &data,
        &[
            "--overlay-removal",
            "remove",
            &json!({
                "frames": frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "output": invalid.display().to_string(),
                "profile": "cinema_magic",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("profile"), "the profile refusal is named: {error}");
    assert!(!invalid.exists());
}

#[test]
fn overlay_remove_writes_every_supported_output_and_rejects_unsupported() {
    let dir = scratch("overlay-formats");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let frames = write_logo_clip(&dir);
    let list = frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>();

    let mov = dir.join("overlay.mov");
    let mkv = dir.join("overlay.mkv");
    let png = dir.join("overlay.png");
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

    // Unsupported extensions fail honestly with exit 1 and zero bytes.
    for name in ["overlay.avi", "overlay.bmp", "overlay.webm"] {
        let output = dir.join(name);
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
        assert!(!output.exists(), "{name} leaves no file behind");
    }

    // An existing output is never overwritten.
    let existing = dir.join("existing.mp4");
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
    let dir = scratch("smart-crop-apply");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let letterbox = bar_picture(&dir, "letterbox.ppm", 8, 8, 0, 0);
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

    let pillarbox = bar_picture(&dir, "pillarbox.ppm", 0, 0, 8, 8);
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

    let mp4 = dir.join("crop.mp4");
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

    // The cropped container reads back with no remaining bars.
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
    assert_eq!(back["borders"]["top"], 0);
    assert_eq!(back["borders"]["bottom"], 0);
    assert_eq!(back["cropped"], false);

    let mov = dir.join("crop.mov");
    let mkv = dir.join("crop.mkv");
    let png = dir.join("crop.png");
    let ppm = dir.join("crop.ppm");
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

    let unsupported = dir.join("crop.webm");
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
    assert!(!unsupported.exists());
}

#[test]
fn smart_crop_reads_saved_settings_and_request_overrides() {
    let dir = scratch("smart-crop-settings");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let letterbox = bar_picture(&dir, "settings.ppm", 8, 8, 0, 0);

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

    // Invalid values are refused instead of silently clamped.
    for pair in ["crop.min_bar=0", "crop.black_luma=-1"] {
        let error = cli_fail(&data, &["--settings-set", pair]);
        assert!(!error.is_empty(), "{pair} is refused");
    }
    let error = cli_fail(
        &data,
        &[
            "--smart-crop",
            "detect",
            &json!({
                "source": letterbox.display().to_string(),
                "max_bar_percent": 120,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("max_bar_percent"), "{error}");
    let error = cli_fail(
        &data,
        &[
            "--smart-crop",
            "detect",
            &json!({
                "source": letterbox.display().to_string(),
                "black_luma": 400,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("black_luma") || error.contains("luma"), "{error}");

    // The layout action measures a real layout file.
    let layout = dir.join("layout.json");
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
    let measured = cli_ok(
        &data,
        &[
            "--smart-crop",
            "layout",
            &json!({ "layout": layout.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(measured["space"], "physical");
    assert_eq!(measured["focus"], 0);
    assert_eq!(measured["displays"].as_array().unwrap().len(), 2);
    assert_eq!(measured["bounds"]["width"], 3200);
    assert_eq!(measured["bounds"]["height"], 720);
}

#[test]
fn smart_crop_detects_bars_on_all_four_sides() {
    let dir = scratch("smart-crop-window");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let window = bar_picture(&dir, "window.ppm", 8, 8, 8, 8);
    let report = cli_ok(
        &data,
        &[
            "--smart-crop",
            "detect",
            &json!({ "source": window.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(report["kind"], "letterbox-and-pillarbox");
    let borders = &report["borders"];
    assert_eq!(borders["top"], 8);
    assert_eq!(borders["bottom"], 8);
    assert_eq!(borders["left"], 8);
    assert_eq!(borders["right"], 8);
    assert_eq!(report["crop_width"], 48);
    assert_eq!(report["crop_height"], 32);
    assert_eq!(report["x"], 8);
    assert_eq!(report["y"], 8);
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port is reported")
        .port()
}

struct Harness {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
}

impl Harness {
    fn start(label: &str) -> Harness {
        let data = scratch(label);
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        fs::write(data.join("studio.json"), json!({"overrides": {}}).to_string()).unwrap();
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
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
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        let key = key.trim().to_string();
        let harness = Harness { port, key, data, child };
        harness.initialize();
        harness
    }

    fn post(&self, body: &V) -> V {
        let raw = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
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
            .expect("a complete HTTP response");
        let text = String::from_utf8_lossy(&response[split + 4..]);
        if text.trim().is_empty() {
            return V::Null;
        }
        serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("the response parses: {e}: {text}"))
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

    fn tool_names(&self) -> Vec<String> {
        let response = self.post(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
        response["result"]["tools"]
            .as_array()
            .expect("tools are listed")
            .iter()
            .map(|tool| tool["name"].as_str().unwrap_or("").to_string())
            .collect()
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
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, args: V) -> String {
        let result = self.call(name, args);
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"].as_str().unwrap_or("").to_string()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn rpc_exposes_both_operations_with_runtime_settings_and_anti_spoof() {
    let server = Harness::start("rpc");
    let dir = scratch("rpc-files");
    let frames = write_logo_clip(&dir);
    let list = frames.iter().map(|p| p.display().to_string()).collect::<Vec<_>>();
    let letterbox = bar_picture(&dir, "rpc-letterbox.ppm", 8, 8, 0, 0);

    let names = server.tool_names();
    assert!(names.contains(&"overlay_removal".to_string()), "overlay_removal is served");
    assert!(names.contains(&"smart_crop".to_string()), "smart_crop is served");

    // overlay_removal detect over RPC.
    let detected = server.ok(
        "overlay_removal",
        json!({"action": "detect", "frames": list}),
    );
    assert!(detected["region_count"].as_u64().unwrap() >= 1);
    assert_eq!(detected["regions"][0]["kind"], "bug");

    // smart_crop runtime settings through the RPC settings surface.
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "10"}));
    let hidden = server.ok(
        "smart_crop",
        json!({
            "action": "detect",
            "source": letterbox.display().to_string(),
        }),
    );
    assert_eq!(hidden["borders"]["top"], 0);
    server.ok("settings_set", json!({"key": "crop.min_bar", "value": "1"}));
    let shown = server.ok(
        "smart_crop",
        json!({
            "action": "detect",
            "source": letterbox.display().to_string(),
        }),
    );
    assert_eq!(shown["borders"]["top"], 8);
    assert_eq!(shown["kind"], "letterbox");

    // Genuine container output through RPC.
    let mkv = dir.join("rpc-clean.mkv");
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

    // Anti-spoofing on RPC: unsupported extension is an error, zero bytes.
    let bogus = dir.join("rpc-crop.avi");
    let error = server.fails(
        "smart_crop",
        json!({
            "action": "apply",
            "source": letterbox.display().to_string(),
            "output": bogus.display().to_string(),
        }),
    );
    assert!(error.contains("extension") || error.contains("format"), "{error}");
    assert!(!bogus.exists(), "the RPC refusal leaves no file behind");

    // A missing output for apply is refused too.
    let error = server.fails(
        "smart_crop",
        json!({"action": "apply", "source": letterbox.display().to_string()}),
    );
    assert!(error.contains("output"), "{error}");
}

#[test]
fn operations_widget_declares_both_operations_with_canonical_digest() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&path).expect("the operations widget declaration reads");
    let mut document: V = serde_json::from_str(&text).expect("valid widget JSON");
    let declared = document
        .as_object_mut()
        .unwrap()
        .remove("content_digest")
        .and_then(|value| value.as_str().map(str::to_string))
        .expect("the declaration carries a content digest");
    let canonical = serde_json::to_string(&document).expect("canonical widget JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "the widget digest matches its content");

    let controls = document["controls"].as_object().expect("controls are declared");
    let overlay = &controls["overlay_removal"];
    let overlay_actions: Vec<&str> = overlay["actions"]
        .as_array()
        .expect("actions are declared")
        .iter()
        .map(|choice| choice.as_str().unwrap())
        .collect();
    assert_eq!(overlay_actions, ["detect", "remove"]);
    let overlay_fields: Vec<&str> = overlay["fields"]
        .as_array()
        .expect("fields are declared")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(overlay_fields.contains(&"source:path"));
    assert!(overlay_fields.contains(&"frames:list:path.path"));
    assert!(overlay_fields.contains(&"profile:choice:screen_capture|tape_restoration"));

    let crop = &controls["smart_crop"];
    let crop_actions: Vec<&str> = crop["actions"]
        .as_array()
        .expect("actions are declared")
        .iter()
        .map(|choice| choice.as_str().unwrap())
        .collect();
    assert_eq!(crop_actions, ["detect", "layout", "apply"]);
    let crop_fields: Vec<&str> = crop["fields"]
        .as_array()
        .expect("fields are declared")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(crop_fields.contains(&"source:path"));
    assert!(crop_fields.contains(&"min_bar:uint"));
}
