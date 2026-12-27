//! End-to-end WebP image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line and the served
//! RPC surface and read back with the product's own WebP decoder, so the
//! pictures are proved to survive the trip rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::preview_stills::decode_webp_bytes;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The colour every fixture pixel carries.
const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("webp-sequence-scratch")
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

// ---------------------------------------------------------------------------
// Fixtures: a real movie written by the product's own encoder.
// ---------------------------------------------------------------------------

/// The alpha value of one fixture pixel.
fn fixture_alpha(frame: usize, x: u32) -> u16 {
    match frame {
        // A fully opaque picture.
        0 => 65_535,
        // A half transparent picture.
        1 => 32_768,
        // A picture that fades across its width, so no two columns agree.
        _ => (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
    }
}

/// A fixture picture with its alpha plane.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(RED, GREEN, BLUE))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures the written picture measures the export and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the uncompressed writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for picture in pictures {
        let mut sample = Vec::with_capacity(picture.pixels().len() * 8);
        for (index, colour) in picture.pixels().iter().enumerate() {
            let alpha = picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(65_535);
            sample.extend_from_slice(&alpha.to_be_bytes());
            sample.extend_from_slice(&colour.r.to_be_bytes());
            sample.extend_from_slice(&colour.g.to_be_bytes());
            sample.extend_from_slice(&colour.b.to_be_bytes());
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the uncompressed frame is written");
    }
    writer.finish().expect("the uncompressed movie is closed");
}

/// The colour sample as the exporter writes it.
fn eight_bit(colour: u16) -> u8 {
    ((u32::from(colour) * 255 + 32768) / 65535) as u8
}

/// Read one written picture back with the product's own decoder.
fn read_webp(path: &Path) -> disc_library::preview_media_io::FrameData {
    let bytes = fs::read(path).expect("the written picture is there");
    decode_webp_bytes(&bytes, 0).expect("the written picture decodes")
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_MODE");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_QUALITY");
    command.env_remove("DISC_LIBRARY_WEBP_SEQUENCE_ALPHA");
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args).output().expect("the product binary runs");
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
    let output = command(data, args).output().expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--webp-sequence", &payload])
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_writes_a_lossless_webp_sequence() {
    let scratch = Scratch::new("lossless");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossless",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["mode"], json!("lossless"));
    assert_eq!(answer["alpha"], json!("keep"));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert_eq!(answer["written_width"], json!(WIDTH as usize));
    assert_eq!(answer["written_height"], json!(HEIGHT as usize));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));

    // The pictures are named and numbered the way the caller asked for.
    let names = answer["files"]
        .as_array()
        .expect("the answer names the written files")
        .iter()
        .map(|file| {
            Path::new(file.as_str().expect("a file name"))
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    assert_eq!(
        names,
        vec!["frame0001.webp", "frame0002.webp", "frame0003.webp"]
    );

    // Every picture carries the pixels of its own frame.
    for (frame, name) in names.iter().enumerate() {
        let picture = read_webp(&output.join(name));
        assert_eq!(picture.width, WIDTH, "the picture {name} keeps its width");
        assert_eq!(picture.height, HEIGHT, "the picture {name} keeps its height");
        assert!(picture.has_alpha, "the picture {name} carries its alpha plane");
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let x = (pixel % WIDTH as usize) as u32;
            let expected_alpha = fixture_alpha(frame, x);
            let actual_alpha = picture.rgba16[pixel * 4 + 3];
            assert_eq!(
                actual_alpha,
                u16::from(expected_alpha >> 8) * 257,
                "the picture {name} pixel {pixel} keeps its alpha"
            );
            assert_eq!(
                picture.rgb[pixel * 3],
                eight_bit(RED),
                "the picture {name} pixel {pixel} keeps its red"
            );
            assert_eq!(
                picture.rgb[pixel * 3 + 1],
                eight_bit(GREEN),
                "the picture {name} pixel {pixel} keeps its green"
            );
            assert_eq!(
                picture.rgb[pixel * 3 + 2],
                eight_bit(BLUE),
                "the picture {name} pixel {pixel} keeps its blue"
            );
        }
    }
}

#[test]
fn the_lossy_encoding_writes_the_named_range_and_numbering() {
    let scratch = Scratch::new("lossy");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossy",
            "quality": 70,
            "alpha": "discard",
            "frame_start": 1,
            "frame_count": 1,
            "prefix": "plate",
            "start_number": 7,
            "digits": 3,
        }),
    );
    assert_eq!(answer["mode"], json!("lossy"));
    assert_eq!(answer["quality"], json!(70));
    assert_eq!(answer["alpha"], json!("discard"));
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));

    // The range starts at the second frame and the name carries its number.
    let names = answer["files"]
        .as_array()
        .expect("the answer names the written files")
        .iter()
        .map(|file| {
            Path::new(file.as_str().expect("a file name"))
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    assert_eq!(names, vec!["plate007.webp"]);

    // The lossy picture carries the colour of its frame and no alpha plane.
    let picture = read_webp(&output.join("plate007.webp"));
    assert_eq!(picture.width, WIDTH);
    assert_eq!(picture.height, HEIGHT);
    assert!(!picture.has_alpha, "the lossy picture drops the alpha plane");
    for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
        let expected = eight_bit(RED) as i32;
        let actual = picture.rgb[pixel * 3] as i32;
        assert!(
            (actual - expected).abs() <= 24,
            "the lossy pixel {pixel} keeps its red: {actual} against {expected}"
        );
    }
}

#[test]
fn the_sequence_runs_at_the_rate_the_caller_names() {
    let scratch = Scratch::new("rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(answer["fps_denominator"], json!(1));
    // Three pictures of a 24 frame a second source hold two pictures of a
    // 12 frame a second sequence.
    assert_eq!(answer["frames"], json!(2));
    let written = fs::read_dir(&output)
        .expect("the output folder is there")
        .count();
    assert_eq!(written, 2, "the sequence holds two pictures");
}

#[test]
fn a_saved_setting_names_the_encoding() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = cli_ok(&data, &["--settings-set", "webp_sequence.mode=lossy"]);
    assert_eq!(answer["key"], json!("webp_sequence.mode"));
    assert_eq!(answer["value"], json!("lossy"));

    let output = root.join("sequence");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(result["mode"], json!("lossy"), "the saved setting names the encoding");
    assert_eq!(result["alpha"], json!("keep"), "the saved alpha choice is the default");
}

#[test]
fn a_bad_request_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--webp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "mode": "not_a_mode",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("not_a_mode"),
        "the refusal names the bad mode: {error}"
    );
    assert!(
        !output.exists(),
        "the refused export wrote no file"
    );
}

#[test]
fn a_frame_range_that_lies_past_the_source_is_refused() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--webp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_start": 99,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("past the end"),
        "the refusal names the range: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port is free");
    let port = listener.local_addr().expect("the port is reported").port();
    drop(listener);
    port
}

/// The settings file the served product reads; line index 9 opens the door.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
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
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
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
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_writes_the_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("webp_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "mode",
        "quality",
        "alpha",
        "frame_start",
        "frame_count",
        "frame_rate",
        "prefix",
        "start_number",
        "digits",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(
        properties["mode"]["enum"],
        json!(["lossless", "lossy"])
    );
    assert_eq!(
        properties["alpha"]["enum"],
        json!(["keep", "discard"])
    );

    let answer = server.call(
        "webp_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "lossless",
            "alpha": "keep",
            "prefix": "served",
            "digits": 2,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(result["alpha_written"], json!(true));
    assert_eq!(result["frames"], json!(FRAMES));

    // The pictures are on the disk, named the way the caller asked for.
    let mut names = fs::read_dir(&output)
        .expect("the output folder is there")
        .map(|entry| entry.expect("an entry").file_name().to_string_lossy().to_string())
        .collect::<Vec<String>>();
    names.sort();
    assert_eq!(names, vec!["served01.webp", "served02.webp", "served03.webp"]);
    let picture = read_webp(&output.join("served01.webp"));
    assert_eq!(picture.width, WIDTH);
    assert_eq!(picture.height, HEIGHT);
    assert!(picture.has_alpha, "the served picture carries its alpha plane");
}
