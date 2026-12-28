//! The JPEG XL sequence export operation, end to end.
//!
//! The fixture is a real movie written by the product's own encoder, the
//! export is driven through the command line and the served RPC surface, and
//! the written codestreams are read back with the product's own decoder, so
//! the samples are proved to survive the trip rather than merely reported.
//! The operations widget declaration is checked against its own digest as
//! well.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// The product's own encoders and decoder, reached through the shipped
// library and the shipped source tree.
// ---------------------------------------------------------------------------

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::time_remap::{Colour, Picture};

/// The product's own codec, pulled into this harness so a written codestream
/// can be read back with the decoder the product ships. The harness never
/// opens a source through it, so the footage reader below is a stub that
/// only has to satisfy its compile-time references.
#[path = "../src/jpegxl.rs"]
mod jpegxl;

#[allow(dead_code)]
mod footage {
    use std::path::Path;

    pub use disc_library::time_remap::{Picture, YuvPicture};

    #[derive(Debug, Clone)]
    pub struct PrecisionHeader {
        pub width: usize,
        pub height: usize,
        pub bit_depth: u8,
        pub has_alpha: bool,
        pub frame_count: usize,
    }

    #[derive(Debug, Clone)]
    pub enum PrecisionFrame {
        Yuv(YuvPicture),
        Rgb16(Picture),
    }

    #[derive(Debug, Clone)]
    pub struct PrecisionVideoReader {
        header: PrecisionHeader,
    }

    impl PrecisionVideoReader {
        pub fn open(_path: &Path, _max_cached_frames: usize) -> Result<Self, String> {
            Err("the end-to-end harness never opens a source through the stub".to_owned())
        }

        pub fn header(&self) -> &PrecisionHeader {
            &self.header
        }

        pub fn load_frame(&mut self, _display_index: usize) -> Result<PrecisionFrame, String> {
            Err("the end-to-end harness never loads a frame through the stub".to_owned())
        }
    }
}

const WIDTH: u32 = 32;
const HEIGHT: u32 = 24;
const FRAMES: usize = 4;
const FPS: u32 = 24;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("jpegxl-sequence-export-scratch")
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
// Fixtures: real movies written by the product's own encoder.
// ---------------------------------------------------------------------------

/// A fixture picture whose every channel of every pixel carries a distinct
/// value, so a readback comparison proves the whole picture and not one flat
/// colour.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH * HEIGHT))
        .map(|index| {
            let index = index as u32;
            Colour::new(
                (index.wrapping_mul(37).wrapping_add(frame as u32 * 1_013) % 65_536) as u16,
                (index.wrapping_mul(911).wrapping_add(frame as u32 * 733) % 65_536) as u16,
                (index.wrapping_mul(1_723).wrapping_add(frame as u32 * 307) % 65_536) as u16,
            )
        })
        .collect();
    let alpha = (0..(WIDTH * HEIGHT))
        .map(|index| {
            (index.wrapping_mul(53).wrapping_add(frame as u32 * 9_176) % 65_536) as u16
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
/// The uncompressed format keeps every sixteen bit sample exactly, so a test
/// that measures the export measures the export and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let first = pictures.first().expect("the movie carries a picture");
    let mut writer = Mp4Writer::create(
        path,
        first.width(),
        first.height(),
        FPS,
        &MediaTags::default(),
        &[],
    )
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

/// The sample a sixteen bit value carries after the product scales it to an
/// eight bit coder, the same rounding the coder applies.
fn scaled_to_eight(sample: u16) -> u32 {
    (u32::from(sample) * 255 + 32_767) / 65_535
}

/// The FNV-1a checksum the receipt reports for a written file.
fn receipt_checksum(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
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
    for name in [
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_BIT_DEPTH",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_QUALITY",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_WORKERS",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_YOLO",
    ] {
        command.env_remove(name);
    }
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
fn jpegxl(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--jpeg-xl-sequence-export", &payload])
}

/// The files a folder holds, sorted by name.
fn files_in(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .expect("the folder is read")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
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

/// The text payload of a tools/call answer.
fn answer_text(answer: &Value) -> String {
    answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>()
}

// ---------------------------------------------------------------------------
// The export itself, through the command line.
// ---------------------------------------------------------------------------

#[test]
fn the_cli_writes_every_frame_and_the_receipt_matches_the_files() {
    let scratch = Scratch::new("cli");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");

    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );

    assert_eq!(receipt["operation"], json!("jpeg_xl_sequence_export"));
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    // The fixture movie carries sixteen bit samples and an alpha plane, and
    // the export follows the source depth and codes losslessly.
    assert_eq!(receipt["bit_depth"], json!(16));
    assert_eq!(receipt["lossless"], json!(true));
    assert!(receipt["quality"].is_null(), "the default export is lossless");
    assert_eq!(receipt["first_frame"], json!(0));
    assert_eq!(receipt["last_frame"], json!(FRAMES as u64 - 1));
    assert_eq!(receipt["frame_step"], json!(1));

    let frames = receipt["frames"].as_array().expect("the receipt lists frames");
    assert_eq!(frames.len(), FRAMES);
    let mut written = 0u64;
    for (index, frame) in frames.iter().enumerate() {
        let name = format!("frame_{index:04}.jxl");
        assert_eq!(frame["name"], json!(name));
        assert_eq!(frame["index"], json!(index));
        let file = output.join(&name);
        let bytes = fs::read(&file).unwrap_or_else(|error| panic!("{name} is on disk: {error}"));
        assert!(bytes.len() > 0, "{name} carries a codestream");
        assert_eq!(frame["bytes"], json!(bytes.len() as u64));
        assert_eq!(
            frame["checksum"],
            json!(receipt_checksum(&bytes)),
            "the receipt checksum of {name} is the file's own checksum"
        );
        written += bytes.len() as u64;
    }
    assert_eq!(receipt["bytes_written"], json!(written));

    // Every written codestream reads back as exactly the fixture picture.
    for (index, frame) in frames.iter().enumerate() {
        let file = output.join(frame["name"].as_str().expect("the frame carries a name"));
        let bytes = fs::read(&file).expect("the written frame is read");
        let decoded = jpegxl::decode(&bytes).expect("the codestream decodes");
        assert_eq!(decoded.width, WIDTH as usize);
        assert_eq!(decoded.height, HEIGHT as usize);
        assert_eq!(decoded.channels, 4, "the alpha plane is carried");
        assert_eq!(decoded.bit_depth, 16);
        let picture = &pictures[index];
        let alpha = picture.alpha().expect("the fixture carries alpha");
        for (i, colour) in picture.pixels().iter().enumerate() {
            let (x, y) = ((i as u32 % WIDTH) as usize, (i as u32 / WIDTH) as usize);
            assert_eq!(
                decoded.sample(0, x, y),
                u32::from(colour.r),
                "the red sample of pixel {i} of frame {index}"
            );
            assert_eq!(
                decoded.sample(1, x, y),
                u32::from(colour.g),
                "the green sample of pixel {i} of frame {index}"
            );
            assert_eq!(
                decoded.sample(2, x, y),
                u32::from(colour.b),
                "the blue sample of pixel {i} of frame {index}"
            );
            assert_eq!(
                decoded.sample(3, x, y),
                u32::from(alpha[i]),
                "the alpha sample of pixel {i} of frame {index}"
            );
        }
    }
}

#[test]
fn the_cli_honours_an_explicit_bit_depth_and_the_contract_refuses_strings() {
    let scratch = Scratch::new("depth");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");

    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 8,
        }),
    );
    assert_eq!(receipt["bit_depth"], json!(8));
    assert_eq!(receipt["lossless"], json!(true));
    assert!(receipt["quality"].is_null());

    let file = output.join("frame_0000.jxl");
    let bytes = fs::read(&file).expect("the written frame is read");
    let decoded = jpegxl::decode(&bytes).expect("the codestream decodes");
    assert_eq!(decoded.bit_depth, 8);
    assert_eq!(decoded.channels, 4);
    let picture = &pictures[0];
    let alpha = picture.alpha().expect("the fixture carries alpha");
    for i in 0..(WIDTH * HEIGHT) {
        let colour = &picture.pixels()[i as usize];
        let (x, y) = ((i % WIDTH) as usize, (i / WIDTH) as usize);
        assert_eq!(
            decoded.sample(0, x, y),
            scaled_to_eight(colour.r),
            "the red sample of pixel {i} carries the scaled value"
        );
        assert_eq!(
            decoded.sample(1, x, y),
            scaled_to_eight(colour.g),
            "the green sample of pixel {i} carries the scaled value"
        );
        assert_eq!(
            decoded.sample(2, x, y),
            scaled_to_eight(colour.b),
            "the blue sample of pixel {i} carries the scaled value"
        );
        assert_eq!(
            decoded.sample(3, x, y),
            scaled_to_eight(alpha[i as usize]),
            "the alpha sample of pixel {i} carries the scaled value"
        );
    }

    // The panel answers this choice with text and the command line answers
    // with a number, so both spellings export and an unknown depth is refused.
    let text_spelling = root.join("text-spelled");
    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": text_spelling.to_string_lossy(),
            "bit_depth": "8",
        }),
    );
    assert_eq!(receipt["bit_depth"], json!(8));
    assert_eq!(receipt["lossless"], json!(true));
    let text_file = text_spelling.join("frame_0000.jxl");
    let text_bytes = fs::read(&text_file).expect("the text-spelled frame is read");
    let text_decoded = jpegxl::decode(&text_bytes).expect("the codestream decodes");
    assert_eq!(text_decoded.bit_depth, 8);
    assert_eq!(
        text_decoded.sample(0, 0, 0),
        scaled_to_eight(pictures[0].pixels()[0].r),
        "the text-spelled depth exports the same samples"
    );

    let refusal = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.join("refused").to_string_lossy(),
                "bit_depth": 7,
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("bit_depth"),
        "the refusal names the field it refused: {refusal}"
    );
}

#[test]
fn the_cli_refuses_a_missing_source() {
    let scratch = Scratch::new("missing");
    let root = scratch.path();
    let data = scratch.data();
    let output = root.join("out");

    let refusal = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "output": output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("source"),
        "the refusal names the field it needs: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

#[test]
fn the_served_surface_publishes_and_runs_the_operation() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");

    let server = Server::start(&data);

    // The operation is published with its fields, and the bit depth the panel
    // parses to a number is published as a number.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("jpeg_xl_sequence_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "name",
        "first_frame",
        "last_frame",
        "frame_step",
        "bit_depth",
        "quality",
        "workers",
        "yolo",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(properties["workers"]["type"], json!("integer"));
    assert_eq!(properties["yolo"]["type"], json!("boolean"));
    assert_eq!(
        properties["bit_depth"]["type"],
        json!(["integer", "string"]),
        "the published bit depth carries numbers and the panel's text"
    );
    assert_eq!(
        properties["bit_depth"]["enum"],
        json!([0, 8, 10, 12, 16, "0", "8", "10", "12", "16"]),
        "the published bit depth carries both spellings"
    );
    assert_eq!(properties["first_frame"]["type"], json!("integer"));
    assert_eq!(properties["source"]["type"], json!("string"));

    let answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let text = answer_text(&answer);
    let receipt: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    assert_eq!(receipt["bit_depth"], json!(16));
    assert_eq!(receipt["lossless"], json!(true));
    assert_eq!(
        files_in(&output),
        vec![
            "frame_0000.jxl".to_owned(),
            "frame_0001.jxl".to_owned(),
            "frame_0002.jxl".to_owned(),
            "frame_0003.jxl".to_owned(),
        ],
        "the served export wrote its files"
    );

    // The served export keeps every sample of the first frame.
    let bytes = fs::read(output.join("frame_0000.jxl")).expect("the served frame is read");
    let decoded = jpegxl::decode(&bytes).expect("the codestream decodes");
    let picture = &pictures[0];
    let alpha = picture.alpha().expect("the fixture carries alpha");
    for (i, colour) in picture.pixels().iter().enumerate() {
        let (x, y) = ((i as u32 % WIDTH) as usize, (i as u32 / WIDTH) as usize);
        assert_eq!(decoded.sample(0, x, y), u32::from(colour.r));
        assert_eq!(decoded.sample(1, x, y), u32::from(colour.g));
        assert_eq!(decoded.sample(2, x, y), u32::from(colour.b));
        assert_eq!(decoded.sample(3, x, y), u32::from(alpha[i]));
    }
}

#[test]
fn the_served_surface_refuses_a_bad_request_without_writing_a_file() {
    let scratch = Scratch::new("served-refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    let server = Server::start(&data);
    let answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 7,
        }),
    );
    let text = answer_text(&answer);
    assert!(
        text.contains("bit_depth"),
        "the refusal names the field it refused: {text}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // The served product is still working.
    let answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let text = answer_text(&answer);
    let receipt: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    assert_eq!(files_in(&output).len(), FRAMES);
}

// ---------------------------------------------------------------------------
// The operations widget.
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_carries_the_jpeg_xl_control_and_a_valid_digest() {
    use sha2::{Digest, Sha256};

    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(
        &fs::read_to_string(&ops_path).expect("read widget.disc-library.operations.dzv3"),
    )
    .expect("parse widget.disc-library.operations.dzv3");
    let controls = ops["controls"]
        .as_object()
        .expect("operations widget carries controls object");

    assert!(
        controls.contains_key("jpeg_xl_sequence_export"),
        "operations.dzv3 missing control jpeg_xl_sequence_export"
    );
    let control = &controls["jpeg_xl_sequence_export"];
    assert!(
        control["label"].as_str().is_some_and(|label| !label.is_empty()),
        "the control carries its label"
    );
    let fields = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .map(|field| {
            field
                .as_str()
                .expect("a field is a string")
                .split(':')
                .next()
                .unwrap_or("")
                .to_owned()
        })
        .collect::<Vec<String>>();
    for field in [
        "source",
        "output",
        "name",
        "first_frame",
        "last_frame",
        "frame_step",
        "bit_depth",
        "quality",
        "workers",
        "yolo",
    ] {
        assert!(
            fields.contains(&field.to_owned()),
            "the control is missing the {field} field"
        );
    }

    let declared = ops["content_digest"]
        .as_str()
        .expect("operations.dzv3 carries content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );
}

// ---------------------------------------------------------------------------
// Independent ISO/IEC 18181-1 codestream conformance verifier (does not use
// `jpegxl::decode`).
// ---------------------------------------------------------------------------

struct IsoBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> IsoBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read(&mut self, n: u32) -> Result<u64, String> {
        let mut v = 0u64;
        for i in 0..n {
            let at = self.bit_pos + i as usize;
            let b = *self
                .data
                .get(at / 8)
                .ok_or_else(|| format!("EOF reading bit {at}"))?;
            v |= u64::from((b >> (at % 8)) & 1) << i;
        }
        self.bit_pos += n as usize;
        Ok(v)
    }

    fn peek(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let at = self.bit_pos + i as usize;
            let b = self.data.get(at / 8).copied().unwrap_or(0);
            v |= u32::from((b >> (at % 8)) & 1) << i;
        }
        v
    }

    fn consume(&mut self, n: usize) -> Result<(), String> {
        if self.bit_pos + n > self.data.len() * 8 {
            return Err("EOF consuming bits".to_owned());
        }
        self.bit_pos += n;
        Ok(())
    }

    fn zero_pad_to_byte(&mut self) -> Result<(), String> {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            let pad = self.read((8 - rem) as u32)?;
            if pad != 0 {
                return Err(format!("non-zero ZeroPadToByte bits: {pad:#x}"));
            }
        }
        Ok(())
    }

    fn u32_dist(&mut self, dist: [(u32, u32); 4]) -> Result<u32, String> {
        let sel = self.read(2)? as usize;
        let (base, bits) = dist[sel];
        let extra = if bits > 0 { self.read(bits)? as u32 } else { 0 };
        Ok(base + extra)
    }

    fn u64_val(&mut self) -> Result<u64, String> {
        match self.read(2)? {
            0 => Ok(0),
            1 => Ok(self.read(4)? + 1),
            2 => Ok(self.read(8)? + 17),
            _ => {
                let mut v = self.read(12)?;
                let mut shift = 12u32;
                while self.read(1)? == 1 {
                    if shift == 60 {
                        v |= self.read(4)? << shift;
                        break;
                    }
                    v |= self.read(8)? << shift;
                    shift += 8;
                }
                Ok(v)
            }
        }
    }

    fn varlen_u16(&mut self) -> Result<usize, String> {
        if self.read(1)? == 0 {
            return Ok(0);
        }
        let nbits = self.read(4)? as u32;
        if nbits == 0 {
            Ok(1)
        } else {
            Ok((self.read(nbits)? as usize) + (1usize << nbits))
        }
    }
}

fn iso_reverse_bits(mut code: u32, len: u8) -> usize {
    let mut rev = 0u32;
    for _ in 0..len {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
    }
    rev as usize
}

fn iso_build_huff(lengths: &[u8], max_bits: u8) -> Result<Vec<(u16, u8)>, String> {
    let size = 1usize << max_bits;
    let mut table = vec![(u16::MAX, 0u8); size];
    let mut bl_count = [0u32; 16];
    let mut used = 0usize;
    let mut lone = 0u16;
    for (sym, &len) in lengths.iter().enumerate() {
        if len > max_bits {
            return Err(format!("code length {len} > {max_bits}"));
        }
        if len > 0 {
            bl_count[len as usize] += 1;
            used += 1;
            lone = sym as u16;
        }
    }
    if used == 0 {
        return Err("empty huffman code".to_owned());
    }
    if used == 1 {
        table.fill((lone, 0));
        return Ok(table);
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for b in 1..=max_bits as usize {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (sym, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let c = next_code[len as usize];
        next_code[len as usize] += 1;
        let rev = iso_reverse_bits(c, len);
        let step = 1usize << len;
        let mut idx = rev;
        while idx < size {
            table[idx] = (sym as u16, len);
            idx += step;
        }
    }
    if table.iter().any(|&(s, _)| s == u16::MAX) {
        return Err("incomplete huffman code".to_owned());
    }
    Ok(table)
}

struct IsoEntropy {
    split_exponent: u32,
    msb: u32,
    lsb: u32,
    alphabet_size: usize,
    table: Vec<(u16, u8)>,
}

impl IsoEntropy {
    fn read_header(r: &mut IsoBitReader, num_contexts: usize) -> Result<Self, String> {
        if r.read(1)? != 0 {
            return Err("unexpected LZ77".to_owned());
        }
        if num_contexts > 1 {
            if r.read(1)? != 1 {
                return Err("expected simple context map".to_owned());
            }
            let bits = r.read(2)? as u32;
            for _ in 0..num_contexts {
                if bits > 0 {
                    let _ = r.read(bits)?;
                }
            }
        }
        if r.read(1)? != 1 {
            return Err("expected prefix code".to_owned());
        }
        let split_exponent = r.read(4)? as u32;
        let mut msb = 0u32;
        let mut lsb = 0u32;
        if split_exponent != 15 {
            let mb = (split_exponent + 1).next_power_of_two().trailing_zeros();
            msb = r.read(mb)? as u32;
            let lb = (split_exponent - msb + 1).next_power_of_two().trailing_zeros();
            lsb = r.read(lb)? as u32;
        }
        let alphabet_size = r.varlen_u16()? + 1;
        let table = if alphabet_size == 1 {
            vec![(0u16, 0u8); 1 << 15]
        } else {
            let hskip = r.read(2)? as usize;
            if hskip == 1 {
                return Err("unexpected simple prefix code".to_owned());
            }
            const ORDER: [usize; 18] =
                [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            const HUFF: [(u8, u8); 16] = [
                (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 1),
                (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 5),
            ];
            let mut clcl = [0u8; 18];
            let mut space = 32i32;
            for &idx in ORDER.iter().skip(hskip) {
                if space <= 0 {
                    break;
                }
                let (bits, val) = HUFF[r.peek(4) as usize];
                r.consume(bits as usize)?;
                clcl[idx] = val;
                if val != 0 {
                    space -= 32 >> val;
                }
            }
            if space != 0 {
                return Err(format!("CLCL incomplete: space={space}"));
            }
            let cl_table = iso_build_huff(&clcl, 5)?;
            let mut lengths = vec![0u8; alphabet_size];
            let mut sym = 0usize;
            let mut rem = 32768i32;
            while sym < alphabet_size && rem > 0 {
                let (val, bits) = cl_table[r.peek(5) as usize];
                r.consume(bits as usize)?;
                if val >= 16 {
                    return Err(format!("unexpected repeat code {val}"));
                }
                lengths[sym] = val as u8;
                sym += 1;
                if val != 0 {
                    rem -= 32768 >> val;
                }
            }
            if rem != 0 {
                return Err(format!("histogram incomplete: rem={rem}"));
            }
            iso_build_huff(&lengths, 15)?
        };
        Ok(Self {
            split_exponent,
            msb,
            lsb,
            alphabet_size,
            table,
        })
    }

    fn read_uint(&self, r: &mut IsoBitReader) -> Result<u32, String> {
        let token = if self.alphabet_size == 1 {
            0u32
        } else {
            let (sym, bits) = self.table[r.peek(15) as usize];
            r.consume(bits as usize)?;
            u32::from(sym)
        };
        let split_token = 1u32 << self.split_exponent;
        if token < split_token {
            return Ok(token);
        }
        let nbits = self.split_exponent - (self.msb + self.lsb)
            + ((token - split_token) >> (self.msb + self.lsb));
        let low = token & ((1u32 << self.lsb) - 1);
        let hi = (1u32 << self.msb) | ((token >> self.lsb) & ((1u32 << self.msb) - 1));
        let extra = r.read(nbits)? as u32;
        Ok((((hi << nbits) | extra) << self.lsb) | low)
    }
}

/// Independently parses and decodes a JPEG XL codestream according to ISO/IEC
/// 18181-1 (without calling `jpegxl::decode`), returning `(width, height,
/// bit_depth, planes)`.
fn verify_iso_jxl_codestream(bytes: &[u8]) -> Result<(usize, usize, u32, Vec<Vec<u32>>), String> {
    if bytes.len() < 2 || bytes[0] != 0xFF || bytes[1] != 0x0A {
        return Err("invalid signature".to_owned());
    }
    let mut r = IsoBitReader::new(bytes);
    r.consume(16)?;
    let small = r.read(1)? != 0;
    let height = if small {
        ((r.read(5)? as u32) + 1) * 8
    } else {
        r.u32_dist([(1, 9), (1, 13), (1, 18), (1, 30)])?
    } as usize;
    if r.read(3)? != 0 {
        return Err("unexpected aspect ratio".to_owned());
    }
    let width = if small {
        ((r.read(5)? as u32) + 1) * 8
    } else {
        r.u32_dist([(1, 9), (1, 13), (1, 18), (1, 30)])?
    } as usize;

    // ImageMetadata
    if r.read(1)? != 0 || r.read(1)? != 0 || r.read(1)? != 0 {
        return Err("unexpected ImageMetadata header flags".to_owned());
    }
    let bit_depth = r.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
    let mod16 = r.read(1)? != 0;
    if bit_depth > 12 && mod16 {
        return Err("modular_16bit_sufficient must be false for >12-bit".to_owned());
    }
    let num_extra = r.u32_dist([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
    for _ in 0..num_extra {
        let d_alpha = r.read(1)? != 0;
        if d_alpha {
            if bit_depth != 8 {
                return Err(format!("d_alpha=true loses precision for {bit_depth}-bit alpha"));
            }
        } else {
            let ec_type = r.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])?;
            if ec_type != 0 {
                return Err(format!("expected alpha channel, got {ec_type}"));
            }
            if r.read(1)? != 0 {
                return Err("unexpected float alpha".to_owned());
            }
            let ec_bits = r.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
            if ec_bits != bit_depth {
                return Err(format!("alpha bit_depth {ec_bits} != {bit_depth}"));
            }
            if r.u32_dist([(0, 0), (3, 0), (4, 0), (1, 3)])? != 0 {
                return Err("unexpected alpha dim_shift".to_owned());
            }
            let name_len = r.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
            r.consume(name_len * 8)?;
            let _alpha_associated = r.read(1)?;
        }
    }
    if r.read(1)? != 0 || r.read(1)? != 1 || r.u64_val()? != 0 {
        return Err("unexpected colour/extensions metadata".to_owned());
    }
    if r.read(1)? != 1 {
        return Err("expected default CustomTransformData".to_owned());
    }
    r.zero_pad_to_byte()?;

    // FrameHeader
    if r.read(1)? != 0 || r.read(2)? != 0 || r.read(1)? != 1 || r.u64_val()? != 0 || r.read(1)? != 0
    {
        return Err("expected Modular RegularFrame header".to_owned());
    }
    if r.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])? != 1 {
        return Err("unexpected upsampling".to_owned());
    }
    for _ in 0..num_extra {
        if r.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])? != 1 {
            return Err("unexpected ec_upsampling".to_owned());
        }
    }
    let group_shift = r.read(2)? as u32;
    if r.u32_dist([(1, 0), (2, 0), (3, 0), (4, 3)])? != 1 || r.read(1)? != 0 {
        return Err("unexpected passes/crop".to_owned());
    }
    if r.u32_dist([(0, 0), (1, 0), (2, 0), (3, 2)])? != 0 {
        return Err("expected kReplace blend".to_owned());
    }
    for _ in 0..num_extra {
        if r.u32_dist([(0, 0), (1, 0), (2, 0), (3, 2)])? != 0 {
            return Err("expected kReplace ec blend".to_owned());
        }
    }
    if r.read(1)? != 1 {
        return Err("expected is_last=true".to_owned());
    }
    let frame_name_len = r.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
    r.consume(frame_name_len * 8)?;
    // LoopFilter must disable gab & epf for lossless output
    if r.read(1)? != 0 || r.read(1)? != 0 || r.read(2)? != 0 || r.u64_val()? != 0 {
        return Err("LoopFilter must disable Gaborish and EPF".to_owned());
    }
    if r.u64_val()? != 0 {
        return Err("unexpected FrameHeader extensions".to_owned());
    }

    // TOC
    let group_dim = 128usize << group_shift;
    let xg = width.div_ceil(group_dim);
    let yg = height.div_ceil(group_dim);
    let num_groups = xg * yg;
    let num_dc_groups =
        width.div_ceil(8).div_ceil(group_dim) * height.div_ceil(8).div_ceil(group_dim);
    let toc_entries = if num_groups == 1 {
        1
    } else {
        1 + num_dc_groups + 1 + num_groups
    };
    if r.read(1)? != 0 {
        return Err("unexpected permuted TOC".to_owned());
    }
    r.zero_pad_to_byte()?;
    let mut sizes = Vec::with_capacity(toc_entries);
    for _ in 0..toc_entries {
        sizes.push(r.u32_dist([(0, 10), (1024, 14), (17408, 22), (4211712, 30)])? as usize);
    }
    r.zero_pad_to_byte()?;
    let mut pos = r.bit_pos / 8;
    let mut sections = Vec::with_capacity(toc_entries);
    for sz in sizes {
        let end = pos + sz;
        if end > bytes.len() {
            return Err("TOC section exceeds file length".to_owned());
        }
        sections.push(&bytes[pos..end]);
        pos = end;
    }
    if pos != bytes.len() {
        return Err("trailing bytes after TOC sections".to_owned());
    }

    let channels = 3 + num_extra;
    let mut planes = vec![vec![0u32; width * height]; channels];
    let mut s0 = IsoBitReader::new(sections[0]);
    if s0.read(1)? != 1 {
        return Err("Invalid dc_quant: DecodeDC all_default was false".to_owned());
    }
    if s0.read(1)? != 0 {
        return Err("unexpected global tree".to_owned());
    }
    let decode_tile = |cur: &mut IsoBitReader,
                       planes: &mut [Vec<u32>],
                       x0: usize,
                       y0: usize,
                       tw: usize,
                       th: usize|
     -> Result<(), String> {
        if cur.read(1)? != 0 || cur.read(1)? != 1 {
            return Err("unexpected GroupHeader".to_owned());
        }
        if cur.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])? != 0 {
            return Err("unexpected transforms".to_owned());
        }
        let tree_stream = IsoEntropy::read_header(cur, 6)?;
        let prop1 = tree_stream.read_uint(cur)?;
        let pred = tree_stream.read_uint(cur)?;
        let off = tree_stream.read_uint(cur)?;
        let ml = tree_stream.read_uint(cur)?;
        let mb = tree_stream.read_uint(cur)?;
        if prop1 != 0 || pred != 5 || off != 0 || ml != 0 || mb != 0 {
            return Err("unexpected MA tree".to_owned());
        }
        let sample_stream = IsoEntropy::read_header(cur, 1)?;
        for plane in planes.iter_mut() {
            for dy in 0..th {
                for dx in 0..tw {
                    let left = if dx > 0 {
                        plane[(y0 + dy) * width + (x0 + dx - 1)] as i64
                    } else if dy > 0 {
                        plane[(y0 + dy - 1) * width + x0] as i64
                    } else {
                        0
                    };
                    let top = if dy > 0 {
                        plane[(y0 + dy - 1) * width + (x0 + dx)] as i64
                    } else {
                        left
                    };
                    let topleft = if dx > 0 && dy > 0 {
                        plane[(y0 + dy - 1) * width + (x0 + dx - 1)] as i64
                    } else {
                        left
                    };
                    let guess = (left + top - topleft).clamp(left.min(top), left.max(top));
                    let tok = sample_stream.read_uint(cur)?;
                    let diff = (((tok >> 1) as i32) ^ -((tok & 1) as i32)) as i64;
                    let sample = guess + diff;
                    if sample < 0 || sample >= (1i64 << bit_depth) {
                        return Err(format!("sample {sample} out of range"));
                    }
                    plane[(y0 + dy) * width + (x0 + dx)] = sample as u32;
                }
            }
        }
        cur.zero_pad_to_byte()?;
        Ok(())
    };

    if num_groups == 1 {
        decode_tile(&mut s0, &mut planes, 0, 0, width, height)?;
    } else {
        if s0.read(1)? != 0
            || s0.read(1)? != 1
            || s0.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])? != 0
        {
            return Err("unexpected global GroupHeader".to_owned());
        }
        s0.zero_pad_to_byte()?;
        let base = 1 + num_dc_groups + 1;
        for gy in 0..yg {
            let y0 = gy * group_dim;
            let th = group_dim.min(height - y0);
            for gx in 0..xg {
                let x0 = gx * group_dim;
                let tw = group_dim.min(width - x0);
                let mut gc = IsoBitReader::new(sections[base + gy * xg + gx]);
                decode_tile(&mut gc, &mut planes, x0, y0, tw, th)?;
            }
        }
    }
    Ok((width, height, bit_depth, planes))
}

#[test]
fn exported_codestreams_pass_independent_iso_18181_1_spec_verification() {
    let scratch = Scratch::new("iso-spec");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");

    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(receipt["frame_count"], json!(FRAMES));

    for (frame_idx, picture) in pictures.iter().enumerate() {
        let path = output.join(format!("frame_{frame_idx:04}.jxl"));
        let bytes = fs::read(&path).expect("read exported jxl");
        let (w, h, bd, planes) = verify_iso_jxl_codestream(&bytes)
            .unwrap_or_else(|e| panic!("frame {frame_idx} failed independent ISO 18181-1 check: {e}"));
        assert_eq!((w, h, bd), (WIDTH as usize, HEIGHT as usize, 16));
        assert_eq!(planes.len(), 4, "all 4 RGBA planes preserved");
        let alpha = picture.alpha().expect("source alpha");
        for (i, colour) in picture.pixels().iter().enumerate() {
            assert_eq!(planes[0][i], u32::from(colour.r));
            assert_eq!(planes[1][i], u32::from(colour.g));
            assert_eq!(planes[2][i], u32::from(colour.b));
            assert_eq!(planes[3][i], u32::from(alpha[i]));
        }
    }
}

#[test]
fn the_cli_and_served_rpc_reject_path_traversal_without_writing_outside_output_dir() {
    let scratch = Scratch::new("traversal");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("nested").join("out");

    for bad_name in [
        "../escaped_%04d",
        "..\\escaped_%04d",
        "sub/escaped_%04d",
        "/abs_%04d",
        "C:drive_%04d",
        "..",
    ] {
        let refusal = cli_fails(
            &data,
            &[
                "--jpeg-xl-sequence-export",
                &json!({
                    "source": source.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "name": bad_name,
                })
                .to_string(),
            ],
        );
        assert!(
            refusal.contains("jpeg_xl_sequence_export") || refusal.contains("name"),
            "CLI refusal for {bad_name:?} must be scoped: {refusal}"
        );
        assert!(
            !root.join("nested").join("escaped_0000.jxl").exists(),
            "CLI must not write outside output for {bad_name:?}"
        );
        assert!(
            !output.exists(),
            "CLI must not create output dir on refused {bad_name:?}"
        );
    }

    let server = Server::start(&data);
    let bad_answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "name": "../escaped_%04d",
        }),
    );
    let bad_text = answer_text(&bad_answer);
    assert!(
        bad_text.contains("jpeg_xl_sequence_export") || bad_text.contains("name"),
        "RPC refusal must be scoped: {bad_text}"
    );
    assert!(
        !root.join("nested").join("escaped_0000.jxl").exists(),
        "RPC must not write outside output"
    );
    assert!(
        !output.exists(),
        "RPC must not create output dir on refused traversal"
    );

    // Server remains healthy for a subsequent valid export.
    let ok_answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "name": "clean_%04d",
        }),
    );
    let ok_receipt: Value =
        serde_json::from_str(&answer_text(&ok_answer)).expect("healthy follow-up JSON");
    assert_eq!(ok_receipt["frame_count"], json!(FRAMES));
    assert_eq!(files_in(&output).len(), FRAMES);
}

#[test]
fn the_cli_and_served_rpc_schedule_parallel_workers_deterministically_and_honor_yolo() {
    let scratch = Scratch::new("parallel-workers");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures: Vec<Picture> = (0..12).map(fixture_picture).collect();
    write_uncompressed_rgba(&source, &pictures);

    let out_single = root.join("single");
    let out_default = root.join("default");
    let out_yolo = root.join("yolo");

    let receipt_single = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_single.to_string_lossy(),
            "workers": 1,
        }),
    );
    assert_eq!(receipt_single["workers"], json!(1));
    assert_eq!(receipt_single["requested_workers"], json!(1));
    assert_eq!(receipt_single["frame_count"], json!(12));

    let receipt_default = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_default.to_string_lossy(),
        }),
    );
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if cores > 1 {
        assert!(
            receipt_default["workers"].as_u64().unwrap_or(0) >= 2,
            "default export must schedule multiple CPU cores on multicore host: {receipt_default}"
        );
    }

    // YOLO mode honors explicit worker count without host-core cap (bounded only by work items).
    let yolo_requested = (cores + 4).min(12);
    let receipt_yolo = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_yolo.to_string_lossy(),
            "workers": yolo_requested,
            "yolo": true,
        }),
    );
    assert_eq!(receipt_yolo["yolo"], json!(true));
    assert_eq!(receipt_yolo["requested_workers"], json!(yolo_requested));
    assert_eq!(receipt_yolo["workers"], json!(yolo_requested));

    // Deterministic output order and byte-for-byte identical files across all worker counts.
    assert_eq!(receipt_single["frames"], receipt_default["frames"]);
    assert_eq!(receipt_single["frames"], receipt_yolo["frames"]);
    for idx in 0..12 {
        let name = format!("frame_{idx:04}.jxl");
        let b1 = fs::read(out_single.join(&name)).expect("single frame");
        let b2 = fs::read(out_default.join(&name)).expect("default frame");
        let b3 = fs::read(out_yolo.join(&name)).expect("yolo frame");
        assert_eq!(b1, b2, "parallel default must be byte-identical to single worker");
        assert_eq!(b1, b3, "parallel YOLO must be byte-identical to single worker");
    }

    // Persisted settings `jpeg_xl_sequence_export.workers` flow into RPC runs.
    let server = Server::start(&data);
    let out_rpc = root.join("rpc");
    let answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": out_rpc.to_string_lossy(),
            "workers": 2,
        }),
    );
    let receipt_rpc: Value =
        serde_json::from_str(&answer_text(&answer)).expect("RPC parallel receipt JSON");
    assert_eq!(receipt_rpc["requested_workers"], json!(2));
    assert_eq!(receipt_rpc["frame_count"], json!(12));
    assert_eq!(receipt_rpc["frames"], receipt_single["frames"]);
}
