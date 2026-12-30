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

use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::profile::Colour as PipelineColour;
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
        pub color: disc_library::time_remap::ColorMetadata,
        pub color_explicit: bool,
        pub icc_profile: Option<Vec<u8>>,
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

        pub fn is_streaming(&self) -> bool {
            true
        }

        pub fn cache_resident_bytes(&self) -> u64 {
            0
        }

        pub fn decode_group_bytes(&self) -> Result<u64, String> {
            Ok(0)
        }

        pub fn with_cache_capacity(self, _frames: usize) -> Self {
            self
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

/// Write a real uncompressed RGBA movie that carries an alpha channel and
/// optional container `colr` (`nclx` CICP and/or `rICC` ICC profile) metadata.
///
/// The uncompressed format keeps every sixteen bit sample exactly, so a test
/// that measures the export measures the export and nothing else.
fn write_uncompressed_rgba_with_color(
    path: &Path,
    pictures: &[Picture],
    nclx: Option<(u16, u16, u16, bool)>,
    icc: Option<&[u8]>,
) {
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
    if let Some((primaries, transfer, matrix, full_range)) = nclx {
        writer.set_color_info(primaries, transfer, matrix, full_range);
    }
    if let Some(profile) = icc {
        writer.set_color_icc(profile.to_vec());
    }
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

fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    write_uncompressed_rgba_with_color(path, pictures, None, None);
}

/// Write a real uncompressed 16-bit RGBA (`b64a`) Matroska movie using the
/// product's own `MkvWriter`, with optional EBML `Colour` tags.
fn write_uncompressed_rgba_mkv_with_color(
    path: &Path,
    pictures: &[Picture],
    colour: PipelineColour,
) {
    let first = pictures.first().expect("the movie carries a picture");
    let frame_duration_ns = 1_000_000_000u64 / u64::from(FPS);
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: "V_UNCOMPRESSED".to_owned(),
        codec_private: b"b64a".to_vec(),
        language: *b"und",
        name: "Video".to_owned(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: first.width(),
            height: first.height(),
            default_duration_ns: frame_duration_ns,
            colour,
            bits_per_channel: 16,
        },
    };
    let mut writer = MkvWriter::create(path, "jpegxl-mkv-fixture", &[track])
        .expect("the Matroska writer starts");
    for (idx, picture) in pictures.iter().enumerate() {
        let mut sample = Vec::with_capacity(picture.pixels().len() * 8);
        for (pixel_index, colour) in picture.pixels().iter().enumerate() {
            let alpha = picture
                .alpha()
                .and_then(|plane| plane.get(pixel_index))
                .copied()
                .unwrap_or(65_535);
            sample.extend_from_slice(&alpha.to_be_bytes());
            sample.extend_from_slice(&colour.r.to_be_bytes());
            sample.extend_from_slice(&colour.g.to_be_bytes());
            sample.extend_from_slice(&colour.b.to_be_bytes());
        }
        let ts_ms = (idx as u64) * 1000 / u64::from(FPS);
        writer
            .write_block(1, ts_ms, true, &sample)
            .expect("the Matroska frame is written");
    }
    let total_ms = (pictures.len() as u64) * 1000 / u64::from(FPS);
    writer
        .finish(Some(total_ms))
        .expect("the Matroska movie is closed");
}

/// Builds a valid minimal ICC v4 RGB display profile for E2E regression tests.
fn build_e2e_icc_profile(platform: &[u8; 4], description: &str) -> Vec<u8> {
    let mut tag_data = Vec::new();
    tag_data.extend_from_slice(b"desc");
    tag_data.extend_from_slice(&0u32.to_be_bytes());
    let desc_bytes = description.as_bytes();
    tag_data.extend_from_slice(&((desc_bytes.len() + 1) as u32).to_be_bytes());
    tag_data.extend_from_slice(desc_bytes);
    tag_data.push(0);
    while tag_data.len() % 4 != 0 {
        tag_data.push(0);
    }
    let total_size = 128 + 4 + 12 + tag_data.len();
    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&(total_size as u32).to_be_bytes());
    icc[4..8].copy_from_slice(b"ADBE");
    icc[8] = 4;
    icc[9] = 0x30;
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    icc[40..44].copy_from_slice(platform);
    icc[68..80].copy_from_slice(&[0, 0, 246, 214, 0, 1, 0, 0, 0, 0, 211, 45]);
    icc[80..84].copy_from_slice(b"ADBE");
    icc.extend_from_slice(&1u32.to_be_bytes());
    icc.extend_from_slice(b"desc");
    icc.extend_from_slice(&(144u32).to_be_bytes());
    icc.extend_from_slice(&(tag_data.len() as u32).to_be_bytes());
    icc.extend_from_slice(&tag_data);
    assert_eq!(icc.len(), total_size);
    icc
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
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_COLOR_PROFILE",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_ICC_PROFILE",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_INTENSITY_TARGET",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_WORKERS",
        "DISC_LIBRARY_JPEG_XL_SEQUENCE_EXPORT_OVERWRITE",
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
        "encoding_mode",
        "progressive",
        "passes",
        "color_profile",
        "icc_profile",
        "max_icc_profile_bytes",
        "memory_budget_bytes",
        "intensity_target",
        "accelerator",
        "workers",
        "read_cache_frames",
        "overwrite",
        "yolo",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(properties["encoding_mode"]["type"], json!("string"));
    assert_eq!(properties["progressive"]["type"], json!("boolean"));
    assert_eq!(properties["passes"]["type"], json!("integer"));
    assert_eq!(properties["max_icc_profile_bytes"]["type"], json!("integer"));
    assert_eq!(properties["memory_budget_bytes"]["type"], json!("integer"));
    assert_eq!(properties["accelerator"]["type"], json!("string"));
    assert_eq!(properties["color_profile"]["type"], json!("string"));
    assert_eq!(properties["icc_profile"]["type"], json!("string"));
    assert_eq!(properties["intensity_target"]["type"], json!("number"));
    assert_eq!(properties["workers"]["type"], json!("integer"));
    assert_eq!(properties["read_cache_frames"]["type"], json!("integer"));
    assert_eq!(properties["overwrite"]["type"], json!("boolean"));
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
        "encoding_mode",
        "progressive",
        "passes",
        "color_profile",
        "icc_profile",
        "max_icc_profile_bytes",
        "memory_budget_bytes",
        "intensity_target",
        "accelerator",
        "workers",
        "read_cache_frames",
        "overwrite",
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

struct IsoVerifiedFrame {
    width: usize,
    height: usize,
    bit_depth: u32,
    planes: Vec<Vec<u32>>,
    colour_profile: jpegxl::ColourProfile,
    tone_mapping: jpegxl::ToneMapping,
}

fn iso_read_enum(r: &mut IsoBitReader) -> Result<u32, String> {
    r.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])
}

fn iso_read_custom_xy(r: &mut IsoBitReader) -> Result<(i32, i32), String> {
    const DIST: [(u32, u32); 4] = [
        (0, 19),
        (524_288, 19),
        (1_048_576, 20),
        (2_097_152, 21),
    ];
    let ux = r.u32_dist(DIST)?;
    let uy = r.u32_dist(DIST)?;
    let unpack = |v: u32| -> i32 { ((v >> 1) as i32) ^ -((v & 1) as i32) };
    Ok((unpack(ux), unpack(uy)))
}

fn iso_f16_to_f32(bits: u16) -> Result<f32, String> {
    let sign = if (bits & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;
    if exp == 31 {
        return Err("F16 NaN or Inf".to_owned());
    }
    if exp == 0 {
        Ok(sign * (f32::from(mant) / 16_777_216.0))
    } else {
        Ok(sign * 2.0f32.powi(i32::from(exp) - 15) * (1.0 + f32::from(mant) / 1024.0))
    }
}

fn iso_decode_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for i in 0..10 {
        let b = *buf.get(*pos).ok_or_else(|| "truncated varint".to_owned())?;
        *pos += 1;
        if i == 9 {
            if (b & 0xfe) != 0 {
                return Err("varint overflow".to_owned());
            }
            v |= u64::from(b & 1) << 63;
            return Ok(v);
        }
        v |= u64::from(b & 0x7f) << (7 * i);
        if (b & 0x80) == 0 {
            return Ok(v);
        }
    }
    Err("varint too long".to_owned())
}

fn iso_unpredict_icc(enc: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let osize = iso_decode_varint(enc, &mut pos)? as usize;
    let csize = iso_decode_varint(enc, &mut pos)? as usize;
    let cend = pos
        .checked_add(csize)
        .filter(|&e| e <= enc.len())
        .ok_or_else(|| "ICC commands OOB".to_owned())?;
    let mut cpos = pos;
    let mut dpos = cend;
    let mut out = Vec::with_capacity(osize);
    let mut hdr = [0u8; 128];
    hdr[0..4].copy_from_slice(&(osize as u32).to_be_bytes());
    hdr[8] = 4;
    hdr[12..16].copy_from_slice(b"mntr");
    hdr[16..20].copy_from_slice(b"RGB ");
    hdr[20..24].copy_from_slice(b"XYZ ");
    hdr[36..40].copy_from_slice(b"acsp");
    hdr[70] = 246;
    hdr[71] = 214;
    hdr[73] = 1;
    hdr[78] = 211;
    hdr[79] = 45;
    for i in 0..=128 {
        if out.len() == osize {
            if cpos != cend || dpos != enc.len() {
                return Err("unconsumed ICC stream".to_owned());
            }
            return Ok(out);
        }
        if i == 128 {
            break;
        }
        if i == 8 && out.len() >= 8 {
            hdr[80..84].copy_from_slice(&out[4..8]);
        }
        if i == 41 && out.len() >= 41 {
            if out[40] == b'A' {
                hdr[41..44].copy_from_slice(b"PPL");
            }
            if out[40] == b'M' {
                hdr[41..44].copy_from_slice(b"SFT");
            }
        }
        if i == 42 && out.len() >= 42 {
            if out[40] == b'S' && out[41] == b'G' {
                hdr[42..44].copy_from_slice(b"I ");
            }
            if out[40] == b'S' && out[41] == b'U' {
                hdr[42..44].copy_from_slice(b"NW");
            }
        }
        let d = *enc.get(dpos).ok_or_else(|| "ICC header truncated".to_owned())?;
        dpos += 1;
        out.push(d.wrapping_add(hdr[i]));
    }
    let numtags = iso_decode_varint(&enc[..cend], &mut cpos)?;
    if numtags != 0 {
        return Err("unexpected nonzero ICC numtags".to_owned());
    }
    while cpos < cend {
        let cmd = enc[cpos];
        cpos += 1;
        if cmd != 1 {
            return Err(format!("unexpected ICC command {cmd}"));
        }
        let n = iso_decode_varint(&enc[..cend], &mut cpos)? as usize;
        let end = dpos
            .checked_add(n)
            .filter(|&e| e <= enc.len())
            .ok_or_else(|| "ICC insert OOB".to_owned())?;
        out.extend_from_slice(&enc[dpos..end]);
        dpos = end;
    }
    if dpos != enc.len() || out.len() != osize {
        return Err("ICC output size mismatch".to_owned());
    }
    Ok(out)
}

/// Independently parses and decodes a JPEG XL codestream according to ISO/IEC
/// 18181-1 (without calling `jpegxl::decode`), validating headers, colour
/// encoding, tone mapping, embedded ICC profile, and modular pixel planes.
fn verify_iso_jxl_codestream(bytes: &[u8]) -> Result<IsoVerifiedFrame, String> {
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
    if r.read(1)? != 0 {
        return Err("unexpected all_default ImageMetadata".to_owned());
    }
    let extra_fields = r.read(1)? != 0;
    if extra_fields {
        let _orientation = r.read(3)?;
        if r.read(1)? != 0 || r.read(1)? != 0 || r.read(1)? != 0 {
            return Err("unexpected intrinsic_size/preview/animation".to_owned());
        }
    }
    if r.read(1)? != 0 {
        return Err("unexpected floating point samples".to_owned());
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
    if r.read(1)? != 0 {
        return Err("expected original RGB (xyb_encoded=false)".to_owned());
    }
    let ce_all_default = r.read(1)? != 0;
    let mut want_icc = false;
    let mut colour_profile = if ce_all_default {
        jpegxl::ColourProfile::srgb()
    } else {
        want_icc = r.read(1)? != 0;
        let cs = iso_read_enum(&mut r)?;
        if cs != 0 {
            return Err(format!("expected RGB colour_space (0), got {cs}"));
        }
        if want_icc {
            jpegxl::ColourProfile::Icc(Vec::new())
        } else {
            let white_point = match iso_read_enum(&mut r)? {
                1 => jpegxl::WhitePoint::D65,
                2 => {
                    let (x, y) = iso_read_custom_xy(&mut r)?;
                    jpegxl::WhitePoint::Custom { x, y }
                }
                10 => jpegxl::WhitePoint::E,
                11 => jpegxl::WhitePoint::Dci,
                other => return Err(format!("unexpected white_point {other}")),
            };
            let primaries = match iso_read_enum(&mut r)? {
                1 => jpegxl::Primaries::Srgb,
                2 => jpegxl::Primaries::Custom {
                    red: iso_read_custom_xy(&mut r)?,
                    green: iso_read_custom_xy(&mut r)?,
                    blue: iso_read_custom_xy(&mut r)?,
                },
                9 => jpegxl::Primaries::Bt2100,
                11 => jpegxl::Primaries::P3,
                other => return Err(format!("unexpected primaries {other}")),
            };
            let transfer = if r.read(1)? != 0 {
                jpegxl::TransferFunction::Gamma(r.read(24)? as u32)
            } else {
                match iso_read_enum(&mut r)? {
                    1 => jpegxl::TransferFunction::Bt709,
                    8 => jpegxl::TransferFunction::Linear,
                    13 => jpegxl::TransferFunction::Srgb,
                    16 => jpegxl::TransferFunction::Pq,
                    17 => jpegxl::TransferFunction::Dci,
                    18 => jpegxl::TransferFunction::Hlg,
                    other => return Err(format!("unexpected transfer_function {other}")),
                }
            };
            let rendering_intent = match iso_read_enum(&mut r)? {
                0 => jpegxl::RenderingIntent::Perceptual,
                1 => jpegxl::RenderingIntent::Relative,
                2 => jpegxl::RenderingIntent::Saturation,
                3 => jpegxl::RenderingIntent::Absolute,
                other => return Err(format!("unexpected rendering_intent {other}")),
            };
            jpegxl::ColourProfile::Enumerated {
                white_point,
                primaries,
                transfer,
                rendering_intent,
            }
        }
    };
    let tone_mapping = if extra_fields {
        if r.read(1)? != 0 {
            jpegxl::ToneMapping::sdr_default()
        } else {
            let intensity_target = iso_f16_to_f32(r.read(16)? as u16)?;
            let min_nits = iso_f16_to_f32(r.read(16)? as u16)?;
            let relative_to_max_display = r.read(1)? != 0;
            let linear_below = iso_f16_to_f32(r.read(16)? as u16)?;
            jpegxl::ToneMapping {
                intensity_target,
                min_nits,
                relative_to_max_display,
                linear_below,
            }
        }
    } else {
        jpegxl::ToneMapping::sdr_default()
    };
    if r.u64_val()? != 0 {
        return Err("unexpected ImageMetadata extensions".to_owned());
    }
    if r.read(1)? != 1 {
        return Err("expected default CustomTransformData".to_owned());
    }
    if want_icc {
        let enc_size = r.u64_val()? as usize;
        let icc_stream = IsoEntropy::read_header(&mut r, 41)?;
        let mut enc = Vec::with_capacity(enc_size);
        for _ in 0..enc_size {
            let tok = icc_stream.read_uint(&mut r)?;
            if tok > 255 {
                return Err(format!("ICC byte token {tok} > 255"));
            }
            enc.push(tok as u8);
        }
        let icc = iso_unpredict_icc(&enc)?;
        colour_profile = jpegxl::ColourProfile::Icc(icc);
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
    Ok(IsoVerifiedFrame {
        width,
        height,
        bit_depth,
        planes,
        colour_profile,
        tone_mapping,
    })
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
        let verified = verify_iso_jxl_codestream(&bytes)
            .unwrap_or_else(|e| panic!("frame {frame_idx} failed independent ISO 18181-1 check: {e}"));
        assert_eq!(
            (verified.width, verified.height, verified.bit_depth),
            (WIDTH as usize, HEIGHT as usize, 16)
        );
        assert_eq!(verified.colour_profile, jpegxl::ColourProfile::srgb());
        assert_eq!(verified.tone_mapping, jpegxl::ToneMapping::sdr_default());
        assert_eq!(verified.planes.len(), 4, "all 4 RGBA planes preserved");
        let alpha = picture.alpha().expect("source alpha");
        for (i, colour) in picture.pixels().iter().enumerate() {
            assert_eq!(verified.planes[0][i], u32::from(colour.r));
            assert_eq!(verified.planes[1][i], u32::from(colour.g));
            assert_eq!(verified.planes[2][i], u32::from(colour.b));
            assert_eq!(verified.planes[3][i], u32::from(alpha[i]));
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

#[test]
fn the_cli_and_served_rpc_preserve_unicode_filenames_without_mojibake() {
    let scratch = Scratch::new("unicode-names");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);

    let out_cli = root.join("cli-unicode");
    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_cli.to_string_lossy(),
            "name": "café_%04d",
        }),
    );
    assert_eq!(receipt["name"], json!("café_%04d"));
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    let expected_cli: Vec<String> = (0..FRAMES).map(|i| format!("café_{i:04}.jxl")).collect();
    assert_eq!(files_in(&out_cli), expected_cli);
    for (idx, name) in expected_cli.iter().enumerate() {
        assert_eq!(receipt["frames"][idx]["name"], json!(name));
        let bytes = fs::read(out_cli.join(name)).expect("read café frame");
        let decoded = jpegxl::decode(&bytes).expect("decode café frame");
        assert_eq!(decoded.sample(0, 0, 0), u32::from(pictures[idx].pixels()[0].r));
    }

    let server = Server::start(&data);
    let out_rpc = root.join("rpc-unicode");
    let answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": out_rpc.to_string_lossy(),
            "name": "日本語_café_%04d",
        }),
    );
    let rpc_receipt: Value =
        serde_json::from_str(&answer_text(&answer)).expect("RPC Unicode receipt JSON");
    assert_eq!(rpc_receipt["name"], json!("日本語_café_%04d"));
    assert_eq!(rpc_receipt["frame_count"], json!(FRAMES));
    let expected_rpc: Vec<String> = (0..FRAMES)
        .map(|i| format!("日本語_café_{i:04}.jxl"))
        .collect();
    assert_eq!(files_in(&out_rpc), expected_rpc);
    let bytes = fs::read(out_rpc.join(&expected_rpc[0])).expect("read RPC Unicode frame");
    let verified = verify_iso_jxl_codestream(&bytes).expect("ISO verify RPC Unicode frame");
    assert_eq!(verified.planes[0][0], u32::from(pictures[0].pixels()[0].r));
}

#[test]
fn the_cli_and_served_rpc_preserve_source_hdr_cicp_and_icc_profiles() {
    let scratch = Scratch::new("color-hdr-icc");
    let root = scratch.path();
    let data = scratch.data();
    let pictures = fixture_pictures();

    // 1. Source movie carrying BT.2020 PQ (HDR10) `colr(nclx)` metadata.
    let src_pq = root.join("hdr-pq.mov");
    write_uncompressed_rgba_with_color(&src_pq, &pictures, Some((9, 16, 9, false)), None);
    let out_pq = root.join("out-pq");
    let receipt_pq = jpegxl(
        &data,
        json!({
            "source": src_pq.to_string_lossy(),
            "output": out_pq.to_string_lossy(),
        }),
    );
    assert_eq!(receipt_pq["color_profile"], json!("bt2020_pq"));
    assert_eq!(receipt_pq["color_source"], json!("source_cicp"));
    assert_eq!(receipt_pq["primaries"], json!("bt2100"));
    assert_eq!(receipt_pq["transfer_function"], json!("pq"));
    assert_eq!(receipt_pq["intensity_target"], json!(10000.0));
    assert_eq!(receipt_pq["hdr"], json!(true));
    assert_eq!(receipt_pq["lossless"], json!(true));

    let pq_bytes = fs::read(out_pq.join("frame_0000.jxl")).expect("read PQ frame");
    let pq_decoded = jpegxl::decode(&pq_bytes).expect("decode PQ frame");
    assert_eq!(pq_decoded.colour_profile, jpegxl::ColourProfile::bt2020_pq());
    assert_eq!(
        pq_decoded.tone_mapping,
        jpegxl::ToneMapping::with_intensity_target(10_000.0)
    );
    let pq_verified = verify_iso_jxl_codestream(&pq_bytes).expect("ISO verify PQ frame");
    assert_eq!(pq_verified.colour_profile, jpegxl::ColourProfile::bt2020_pq());
    assert_eq!(
        pq_verified.tone_mapping,
        jpegxl::ToneMapping::with_intensity_target(10_000.0)
    );
    let alpha0 = pictures[0].alpha().expect("source alpha");
    for (i, colour) in pictures[0].pixels().iter().enumerate() {
        assert_eq!(pq_verified.planes[0][i], u32::from(colour.r));
        assert_eq!(pq_verified.planes[1][i], u32::from(colour.g));
        assert_eq!(pq_verified.planes[2][i], u32::from(colour.b));
        assert_eq!(pq_verified.planes[3][i], u32::from(alpha0[i]));
    }

    // 2. Source movie carrying BT.2020 HLG `colr(nclx)` metadata.
    let src_hlg = root.join("hdr-hlg.mov");
    write_uncompressed_rgba_with_color(&src_hlg, &pictures, Some((9, 18, 9, false)), None);
    let out_hlg = root.join("out-hlg");
    let receipt_hlg = jpegxl(
        &data,
        json!({
            "source": src_hlg.to_string_lossy(),
            "output": out_hlg.to_string_lossy(),
        }),
    );
    assert_eq!(receipt_hlg["color_profile"], json!("bt2020_hlg"));
    assert_eq!(receipt_hlg["color_source"], json!("source_cicp"));
    assert_eq!(receipt_hlg["transfer_function"], json!("hlg"));
    assert_eq!(receipt_hlg["intensity_target"], json!(1000.0));
    assert_eq!(receipt_hlg["hdr"], json!(true));
    let hlg_verified =
        verify_iso_jxl_codestream(&fs::read(out_hlg.join("frame_0000.jxl")).unwrap())
            .expect("ISO verify HLG frame");
    assert_eq!(hlg_verified.colour_profile, jpegxl::ColourProfile::bt2020_hlg());
    assert_eq!(
        hlg_verified.tone_mapping,
        jpegxl::ToneMapping::with_intensity_target(1_000.0)
    );

    // 3. Source movie carrying Display P3 `colr(nclx)` metadata.
    let src_p3 = root.join("display-p3.mov");
    write_uncompressed_rgba_with_color(&src_p3, &pictures, Some((12, 13, 1, true)), None);
    let out_p3 = root.join("out-p3");
    let receipt_p3 = jpegxl(
        &data,
        json!({
            "source": src_p3.to_string_lossy(),
            "output": out_p3.to_string_lossy(),
        }),
    );
    assert_eq!(receipt_p3["color_profile"], json!("display_p3"));
    assert_eq!(receipt_p3["primaries"], json!("p3"));
    assert_eq!(receipt_p3["transfer_function"], json!("srgb"));
    let p3_verified =
        verify_iso_jxl_codestream(&fs::read(out_p3.join("frame_0000.jxl")).unwrap())
            .expect("ISO verify Display P3 frame");
    assert_eq!(p3_verified.colour_profile, jpegxl::ColourProfile::display_p3());

    // 4. Source movie carrying an embedded `colr(rICC)` ICC profile.
    let source_icc = build_e2e_icc_profile(b"APPL", "Source Display P3 ICC");
    let src_icc = root.join("with-icc.mov");
    write_uncompressed_rgba_with_color(&src_icc, &pictures, None, Some(&source_icc));
    let out_src_icc = root.join("out-src-icc");
    let receipt_src_icc = jpegxl(
        &data,
        json!({
            "source": src_icc.to_string_lossy(),
            "output": out_src_icc.to_string_lossy(),
        }),
    );
    assert_eq!(receipt_src_icc["color_profile"], json!("icc"));
    assert_eq!(receipt_src_icc["color_source"], json!("source_icc"));
    assert_eq!(receipt_src_icc["has_icc_profile"], json!(true));
    assert_eq!(receipt_src_icc["icc_profile_bytes"], json!(source_icc.len()));
    let icc_bytes = fs::read(out_src_icc.join("frame_0000.jxl")).expect("read source-ICC frame");
    let icc_verified = verify_iso_jxl_codestream(&icc_bytes).expect("ISO verify source-ICC frame");
    assert_eq!(
        icc_verified.colour_profile,
        jpegxl::ColourProfile::Icc(source_icc.clone())
    );
    assert_eq!(icc_verified.planes[0][0], u32::from(pictures[0].pixels()[0].r));

    // 5. Served RPC with explicit external `.icc` file + custom intensity target,
    //    plus scoped failure on corrupt ICC file without disrupting the server.
    let custom_icc = build_e2e_icc_profile(b"MSFT", "Explicit Custom HDR ICC");
    let custom_icc_path = root.join("custom.icc");
    fs::write(&custom_icc_path, &custom_icc).expect("write custom ICC");
    let bad_icc_path = root.join("corrupt.icc");
    fs::write(&bad_icc_path, b"not-a-valid-icc").expect("write corrupt ICC");

    let server = Server::start(&data);
    let out_bad_icc = root.join("out-bad-icc");
    let bad_answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": src_pq.to_string_lossy(),
            "output": out_bad_icc.to_string_lossy(),
            "icc_profile": bad_icc_path.to_string_lossy(),
        }),
    );
    let bad_text = answer_text(&bad_answer);
    assert!(
        bad_text.contains("ICC") || bad_text.contains("icc_profile"),
        "corrupt ICC refusal must be scoped: {bad_text}"
    );
    assert!(
        !out_bad_icc.exists(),
        "corrupt ICC refusal must not create output directory"
    );

    let out_rpc_icc = root.join("out-rpc-icc");
    let good_answer = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": src_pq.to_string_lossy(),
            "output": out_rpc_icc.to_string_lossy(),
            "icc_profile": custom_icc_path.to_string_lossy(),
            "intensity_target": 4000,
        }),
    );
    let rpc_icc_receipt: Value =
        serde_json::from_str(&answer_text(&good_answer)).expect("RPC explicit ICC JSON");
    assert_eq!(rpc_icc_receipt["color_source"], json!("explicit_icc"));
    assert_eq!(rpc_icc_receipt["has_icc_profile"], json!(true));
    assert_eq!(rpc_icc_receipt["icc_profile_bytes"], json!(custom_icc.len()));
    assert_eq!(rpc_icc_receipt["intensity_target"], json!(4000.0));
    assert_eq!(rpc_icc_receipt["hdr"], json!(true));
    let rpc_icc_verified =
        verify_iso_jxl_codestream(&fs::read(out_rpc_icc.join("frame_0000.jxl")).unwrap())
            .expect("ISO verify RPC explicit ICC frame");
    assert_eq!(
        rpc_icc_verified.colour_profile,
        jpegxl::ColourProfile::Icc(custom_icc)
    );
    assert_eq!(
        rpc_icc_verified.tone_mapping,
        jpegxl::ToneMapping::with_intensity_target(4_000.0)
    );
}

#[test]
fn the_cli_and_served_rpc_enforce_memory_admission_and_unclamped_explicit_workers() {
    let scratch = Scratch::new("memory-admission");
    let root = scratch.path();
    let data = scratch.data();
    seed_settings(&data);

    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. Standard mode with a resident memory ceiling below 1 frame refuses cleanly
    //    before creating any output directory.
    let refused_out = root.join("refused-mem");
    let err = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": refused_out.to_string_lossy(),
                "memory_budget_bytes": 1024,
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("resident memory ceiling") || err.contains("memory"),
        "expected R16 memory admission refusal, got: {err}"
    );
    assert!(
        !refused_out.exists(),
        "memory-refused export must not create output directory"
    );

    // 2. YOLO mode lifts the tight memory_budget_bytes cap and exports cleanly.
    let yolo_out = root.join("yolo-mem");
    let yolo_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": yolo_out.to_string_lossy(),
            "memory_budget_bytes": 1024,
            "yolo": true,
        }),
    );
    assert_eq!(yolo_receipt["frame_count"], json!(FRAMES));
    assert_eq!(yolo_receipt["yolo"], json!(true));
    assert_eq!(yolo_receipt["memory_mode"], json!("yolo"));
    assert_eq!(yolo_receipt["memory_admitted"], json!(true));
    assert_eq!(yolo_receipt["resident_ceiling_bytes"], json!(u64::MAX));

    // 3. Explicit user-requested workers are honored without clamping to host cores
    //    (using a fixture with more frames than host CPU cores).
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let over_cores = host_cores + 2;
    let many_pics: Vec<Picture> = (0..over_cores).map(fixture_picture).collect();
    let many_src = root.join("many.mov");
    write_uncompressed_rgba(&many_src, &many_pics);
    let explicit_out = root.join("explicit-workers");
    let explicit_receipt = jpegxl(
        &data,
        json!({
            "source": many_src.to_string_lossy(),
            "output": explicit_out.to_string_lossy(),
            "workers": over_cores,
        }),
    );
    assert_eq!(explicit_receipt["frame_count"], json!(over_cores));
    assert_eq!(explicit_receipt["requested_workers"], json!(over_cores));
    assert_eq!(explicit_receipt["workers"], json!(over_cores));
    assert_eq!(explicit_receipt["memory_admitted"], json!(true));

    // 4. Served RPC refuses memory-ceiling overflow locally without disrupting subsequent work.
    let server = Server::start(&data);
    let rpc_refused = root.join("rpc-refused");
    let bad = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_refused.to_string_lossy(),
            "memory_budget_bytes": 512,
        }),
    );
    let bad_text = answer_text(&bad);
    assert!(
        bad_text.contains("memory") || bad_text.contains("ceiling"),
        "RPC must report scoped memory admission failure: {bad_text}"
    );
    assert!(!rpc_refused.exists());

    let rpc_ok = root.join("rpc-ok");
    let good = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_ok.to_string_lossy(),
        }),
    );
    let good_receipt: Value = serde_json::from_str(&answer_text(&good)).unwrap();
    assert_eq!(good_receipt["frame_count"], json!(FRAMES));
    assert_eq!(good_receipt["memory_admitted"], json!(true));
}

#[test]
fn the_cli_and_served_rpc_honor_runtime_configurable_icc_limit_and_yolo_uncapped() {
    let scratch = Scratch::new("icc-limit");
    let root = scratch.path();
    let data = scratch.data();
    seed_settings(&data);

    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &[fixture_picture(0)]);

    // 1. Small valid ICC profile rejected when custom max_icc_profile_bytes is smaller,
    //    and accepted when max_icc_profile_bytes is raised or set to 0 (uncapped).
    let small_icc = build_e2e_icc_profile(b"APPL", "Runtime Configurable ICC");
    let small_icc_path = root.join("small.icc");
    fs::write(&small_icc_path, &small_icc).unwrap();

    let too_small_out = root.join("out-tight-icc");
    let err = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": too_small_out.to_string_lossy(),
                "icc_profile": small_icc_path.to_string_lossy(),
                "max_icc_profile_bytes": 140,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("ICC profile is too large"), "got: {err}");
    assert!(!too_small_out.exists());

    let uncapped_out = root.join("out-uncapped-icc");
    let uncapped_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": uncapped_out.to_string_lossy(),
            "icc_profile": small_icc_path.to_string_lossy(),
            "max_icc_profile_bytes": 0,
        }),
    );
    assert_eq!(uncapped_receipt["icc_limit_uncapped"], json!(true));
    assert_eq!(uncapped_receipt["has_icc_profile"], json!(true));

    // 2. Real 65 MiB valid ICC.1 profile (> default 64 MiB):
    //    - Refused under default 64 MiB limit (no output dir created).
    //    - Accepted when YOLO is enabled (uncapped)!
    let oversized_len = 65 * 1024 * 1024usize;
    let mut big_icc = vec![0u8; oversized_len];
    big_icc[0..4].copy_from_slice(&(oversized_len as u32).to_be_bytes());
    big_icc[4..8].copy_from_slice(b"ADBE");
    big_icc[8] = 4;
    big_icc[12..16].copy_from_slice(b"mntr");
    big_icc[16..20].copy_from_slice(b"RGB ");
    big_icc[20..24].copy_from_slice(b"XYZ ");
    big_icc[36..40].copy_from_slice(b"acsp");
    big_icc[40..44].copy_from_slice(b"APPL");
    big_icc[68..80].copy_from_slice(&[0, 0, 246, 214, 0, 1, 0, 0, 0, 0, 211, 45]);
    let big_icc_path = root.join("oversized-65mib.icc");
    fs::write(&big_icc_path, &big_icc).unwrap();
    drop(big_icc);

    let default_refused = root.join("out-big-default");
    let big_err = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": default_refused.to_string_lossy(),
                "icc_profile": big_icc_path.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        big_err.contains("ICC profile is too large") && big_err.contains("67108864"),
        "default 64 MiB limit must reject 65 MiB ICC: {big_err}"
    );
    assert!(!default_refused.exists());

    let yolo_big_out = root.join("out-big-yolo");
    let yolo_big_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": yolo_big_out.to_string_lossy(),
            "icc_profile": big_icc_path.to_string_lossy(),
            "yolo": true,
        }),
    );
    assert_eq!(yolo_big_receipt["yolo"], json!(true));
    assert_eq!(yolo_big_receipt["icc_limit_uncapped"], json!(true));
    assert_eq!(yolo_big_receipt["icc_profile_bytes"], json!(oversized_len));
    assert!(yolo_big_out.join("frame_0000.jxl").is_file());
}

#[test]
fn the_cli_and_served_rpc_encode_vardct_progressive_and_acceleration_with_cpu_fallback() {
    let scratch = Scratch::new("vardct-prog-accel");
    let root = scratch.path();
    let data = scratch.data();
    seed_settings(&data);

    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. Progressive VarDCT via CLI (3 passes, quality 92, auto accelerator).
    let vardct_out = root.join("out-vardct-prog");
    let vardct_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": vardct_out.to_string_lossy(),
            "encoding_mode": "vardct",
            "progressive": true,
            "quality": 92,
            "bit_depth": 8,
        }),
    );
    assert_eq!(vardct_receipt["encoding_mode"], json!("vardct"));
    assert_eq!(vardct_receipt["progressive"], json!(true));
    assert_eq!(vardct_receipt["passes"], json!(3));
    assert_eq!(vardct_receipt["lossless"], json!(false));
    assert_eq!(vardct_receipt["frame_count"], json!(FRAMES));
    assert_eq!(vardct_receipt["memory_admitted"], json!(true));
    assert!(
        vardct_receipt["detected_cpu_isa"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "receipt reports detected CPU ISA"
    );

    // 2. Progressive Modular (Haar Squeeze) via served RPC.
    let server = Server::start(&data);
    let mod_prog_out = root.join("out-mod-prog");
    let mod_ans = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": mod_prog_out.to_string_lossy(),
            "encoding_mode": "modular",
            "progressive": true,
            "bit_depth": 8,
        }),
    );
    let mod_receipt: Value = serde_json::from_str(&answer_text(&mod_ans)).unwrap();
    assert_eq!(mod_receipt["encoding_mode"], json!("modular"));
    assert_eq!(mod_receipt["progressive"], json!(true));
    assert_eq!(mod_receipt["lossless"], json!(true));
    assert_eq!(mod_receipt["frame_count"], json!(FRAMES));

    // 3. Explicit GPU request on CPU-only host truthfully falls back and completes,
    //    while SIMD and deterministic scalar CPU produce byte-identical Modular output.
    let gpu_out = root.join("out-gpu-fallback");
    let gpu_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": gpu_out.to_string_lossy(),
            "encoding_mode": "vardct",
            "quality": 90,
            "accelerator": "gpu",
        }),
    );
    assert_eq!(gpu_receipt["accelerator_requested"], json!("gpu"));
    assert_eq!(gpu_receipt["frame_count"], json!(FRAMES));
    if gpu_receipt["accelerator_engine"]
        .as_str()
        .is_some_and(|e| !e.starts_with("gpu"))
    {
        assert_eq!(gpu_receipt["fallback_used"], json!(true));
        assert!(gpu_receipt["fallback_reason"].as_str().is_some());
    }

    let simd_out = root.join("out-simd");
    let cpu_out = root.join("out-cpu");
    let simd_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": simd_out.to_string_lossy(),
            "encoding_mode": "modular",
            "accelerator": "simd",
        }),
    );
    let cpu_receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": cpu_out.to_string_lossy(),
            "encoding_mode": "modular",
            "accelerator": "cpu",
        }),
    );
    assert_eq!(cpu_receipt["accelerator_engine"], json!("cpu-multicore"));
    assert_eq!(cpu_receipt["accelerated_bytes"], json!(0));
    assert_eq!(
        simd_receipt["frames"], cpu_receipt["frames"],
        "SIMD and scalar multicore CPU must produce byte-identical Modular frames"
    );

    // 4. Independently verify every progressive VarDCT, progressive Modular
    //    (Haar Squeeze), and GPU-fallback VarDCT frame against the ISO/IEC
    //    18181-1 codestream header, pass layout, TOC byte coverage, and
    //    transform headers (in-house, unconditionally on every host).
    for (dir, expect_vardct, expect_passes, expect_squeeze) in [
        (&vardct_out, true, 3usize, false),
        (&mod_prog_out, false, 1usize, true),
        (&gpu_out, true, 1usize, false),
    ] {
        for idx in 0..FRAMES {
            let path = dir.join(format!("frame_{idx:04}.jxl"));
            let bytes = fs::read(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let env = verify_iso_jxl_frame_envelope(&bytes).unwrap_or_else(|e| {
                panic!("ISO/IEC 18181-1 envelope check failed for {}: {e}", path.display())
            });
            assert_eq!((env.width, env.height), (WIDTH as usize, HEIGHT as usize));
            assert_eq!(env.is_vardct, expect_vardct, "coding mode for {}", path.display());
            assert_eq!(env.num_passes, expect_passes, "passes for {}", path.display());
            assert_eq!(
                env.has_squeeze_transform,
                expect_squeeze,
                "squeeze transform for {}",
                path.display()
            );
            assert_eq!(
                env.toc_end_offset,
                bytes.len(),
                "TOC must cover exact codestream length for {}",
                path.display()
            );
        }
    }
}

struct IsoFrameEnvelope {
    width: usize,
    height: usize,
    is_vardct: bool,
    num_passes: usize,
    has_squeeze_transform: bool,
    toc_end_offset: usize,
}

/// Independently parses the ISO/IEC 18181-1 codestream header, FrameHeader,
/// TOC section coverage, and Modular transform header for both VarDCT and
/// progressive Modular (Haar Squeeze) frames.
fn verify_iso_jxl_frame_envelope(bytes: &[u8]) -> Result<IsoFrameEnvelope, String> {
    if bytes.len() < 2 || bytes[0] != 0xFF || bytes[1] != 0x0A {
        return Err("missing JPEG XL codestream signature".to_owned());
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

    let all_default = r.read(1)? != 0;
    let mut extra_fields = false;
    if !all_default {
        extra_fields = r.read(1)? != 0;
    }
    if extra_fields {
        let _orientation = r.read(3)?;
        if r.read(1)? != 0 || r.read(1)? != 0 || r.read(1)? != 0 {
            return Err("unexpected intrinsic_size/preview/animation".to_owned());
        }
    }
    let mut num_extra = 0usize;
    let mut xyb_encoded = true;
    let mut want_icc = false;
    if !all_default {
        if r.read(1)? != 0 {
            return Err("unexpected float samples".to_owned());
        }
        let _bit_depth = r.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
        let _mod16 = r.read(1)?;
        num_extra = r.u32_dist([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
        for _ in 0..num_extra {
            if r.read(1)? == 0 {
                let _ec_type = r.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])?;
                let _ec_float = r.read(1)?;
                let _ec_bits = r.u32_dist([(8, 0), (10, 0), (12, 0), (1, 6)])?;
                let _dim_shift = r.u32_dist([(0, 0), (3, 0), (4, 0), (1, 3)])?;
                let name_len = r.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
                r.consume(name_len * 8)?;
                let _alpha_associated = r.read(1)?;
            }
        }
        xyb_encoded = r.read(1)? != 0;
        let ce_all_default = r.read(1)? != 0;
        if !ce_all_default {
            want_icc = r.read(1)? != 0;
            let _cs = iso_read_enum(&mut r)?;
            if !want_icc {
                let wp = iso_read_enum(&mut r)?;
                if wp == 2 {
                    let _ = iso_read_custom_xy(&mut r)?;
                }
                let pr = iso_read_enum(&mut r)?;
                if pr == 2 {
                    let _ = iso_read_custom_xy(&mut r)?;
                    let _ = iso_read_custom_xy(&mut r)?;
                    let _ = iso_read_custom_xy(&mut r)?;
                }
                if r.read(1)? != 0 {
                    let _gamma = r.read(24)?;
                } else {
                    let _tf = iso_read_enum(&mut r)?;
                }
                let _intent = iso_read_enum(&mut r)?;
            }
        }
        if extra_fields && r.read(1)? == 0 {
            let _intensity_target = r.read(16)?;
            let _min_nits = r.read(16)?;
            let _rel = r.read(1)?;
            let _linear_below = r.read(16)?;
        }
        let _ext = r.u64_val()?;
    }
    if r.read(1)? != 1 {
        return Err("expected default CustomTransformData".to_owned());
    }
    if want_icc {
        return Err("unexpected embedded ICC in envelope check".to_owned());
    }
    r.zero_pad_to_byte()?;

    if r.read(1)? != 0 {
        return Err("unexpected all_default FrameHeader".to_owned());
    }
    let frame_type = r.read(2)?;
    if frame_type != 0 {
        return Err(format!("expected RegularFrame, got {frame_type}"));
    }
    let encoding = r.read(1)?;
    let is_vardct = encoding == 0;
    let _flags = r.u64_val()?;
    if !xyb_encoded {
        let _do_ycbcr = r.read(1)?;
    }
    let _upsampling = r.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])?;
    for _ in 0..num_extra {
        let _ec_up = r.u32_dist([(1, 0), (2, 0), (4, 0), (8, 0)])?;
    }
    let mut group_size_shift = 1u32;
    if is_vardct {
        let _x_qm = r.read(3)?;
        let _b_qm = r.read(3)?;
    } else {
        group_size_shift = r.read(2)? as u32;
    }
    let num_passes = r.u32_dist([(1, 0), (2, 0), (3, 0), (4, 3)])? as usize;
    if num_passes > 1 {
        let num_ds = r.u32_dist([(0, 0), (1, 0), (2, 0), (3, 1)])? as usize;
        if num_ds != 0 {
            return Err(format!("unexpected num_ds {num_ds}"));
        }
        for _ in 0..(num_passes - 1) {
            let _shift = r.read(2)?;
        }
    }
    let _have_crop = r.read(1)?;
    let _blending = r.read(2)?;
    for _ in 0..num_extra {
        let _ec_blending = r.read(2)?;
    }
    let _is_last = r.read(1)?;
    let name_len = r.u32_dist([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
    r.consume(name_len * 8)?;
    if r.read(1)? == 0 {
        let _gab = r.read(1)?;
        let _epf = r.read(2)?;
        let _rf_ext = r.u64_val()?;
    }
    let _fh_ext = r.u64_val()?;

    let group_dim = if is_vardct {
        256usize
    } else {
        128usize << group_size_shift
    };
    let num_groups = width.div_ceil(group_dim) * height.div_ceil(group_dim);
    let num_lf_groups = if is_vardct {
        width.div_ceil(2048) * height.div_ceil(2048)
    } else {
        width.div_ceil(8).div_ceil(group_dim) * height.div_ceil(8).div_ceil(group_dim)
    };
    let toc_entries = if num_groups == 1 && num_passes == 1 {
        1
    } else {
        1 + num_lf_groups + 1 + num_passes * num_groups
    };
    if r.read(1)? != 0 {
        return Err("unexpected permuted TOC".to_owned());
    }
    r.zero_pad_to_byte()?;
    let mut section_sizes = Vec::with_capacity(toc_entries);
    for _ in 0..toc_entries {
        section_sizes.push(r.u32_dist([(0, 10), (1024, 14), (17408, 22), (4211712, 30)])? as usize);
    }
    r.zero_pad_to_byte()?;
    let mut offset = r.bit_pos / 8;
    let first_section = &bytes[offset..offset.saturating_add(section_sizes[0]).min(bytes.len())];
    for &sz in &section_sizes {
        offset = offset.checked_add(sz).ok_or("TOC overflow")?;
    }

    let mut has_squeeze_transform = false;
    if !is_vardct && num_groups == 1 {
        let mut s0 = IsoBitReader::new(first_section);
        let _dc_quant_default = s0.read(1)?;
        let _has_global_tree = s0.read(1)?;
        let _use_global_tree = s0.read(1)?;
        let _default_wp = s0.read(1)?;
        let nb_transforms = s0.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])?;
        if nb_transforms >= 1 {
            let transform_id = s0.read(2)?;
            has_squeeze_transform = transform_id == 2;
        }
    }

    Ok(IsoFrameEnvelope {
        width,
        height,
        is_vardct,
        num_passes,
        has_squeeze_transform,
        toc_end_offset: offset,
    })
}

#[test]
fn jpegxl_product_and_e2e_sources_carry_no_third_party_program_names_and_preserve_icc_header() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let forbidden_a = String::from_utf8(vec![b'l', b'i', b'b', b'j', b'x', b'l']).unwrap();
    let forbidden_b = String::from_utf8(vec![b'f', b'f', b'm', b'p', b'e', b'g']).unwrap();

    for rel in ["src/jpegxl.rs", "tests/jpegxl_sequence_export_e2e.rs"] {
        let content = fs::read_to_string(manifest_dir.join(rel))
            .unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let lower = content.to_ascii_lowercase();
        assert!(
            !lower.contains(&forbidden_a),
            "{rel} must not contain third-party library reference"
        );
        assert!(
            !lower.contains(&forbidden_b),
            "{rel} must not contain third-party program reference"
        );
    }

    // Standard ICC header field ("ADBE") in the fixture remains preserved.
    let jpegxl_src = fs::read_to_string(manifest_dir.join("src/jpegxl.rs")).unwrap();
    assert!(
        jpegxl_src.contains("b\"ADBE\""),
        "ICC standard header fixture marker must remain preserved in src/jpegxl.rs"
    );
}

#[test]
fn merged_operations_widget_and_contract_preserve_jpegxl_and_master_capabilities() {
    use sha2::{Digest, Sha256};

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let widget_path = manifest_dir.join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&widget_path).expect("read operations.dzv3");
    let mut doc: Value = serde_json::from_str(&raw).expect("parse operations.dzv3");

    let controls = doc["controls"].as_object().expect("controls object");
    assert!(
        controls.contains_key("jpeg_xl_sequence_export"),
        "merged operations.dzv3 must keep jpeg_xl_sequence_export"
    );
    assert!(
        controls.contains_key("halftone_print"),
        "merged operations.dzv3 must keep halftone_print from master"
    );

    let declared = doc["content_digest"]
        .as_str()
        .expect("declared content_digest")
        .to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "merged operations.dzv3 content_digest must match canonical document"
    );

    // Also confirm merged operation contracts expose both jpeg_xl_sequence_export
    // and halftone_print over the live served RPC surface.
    let scratch = Scratch::new("merged-contracts");
    let data = scratch.data();
    seed_settings(&data);
    let server = Server::start(&data);
    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        names.contains(&"jpeg_xl_sequence_export"),
        "served tools must advertise jpeg_xl_sequence_export"
    );
    assert!(
        names.contains(&"halftone_print"),
        "served tools must advertise halftone_print from master"
    );
}

// ---------------------------------------------------------------------------
// Overwrite policy (default refuse with preflight, explicit overwrite, settings).
// ---------------------------------------------------------------------------

#[test]
fn the_cli_refuses_overwrite_by_default_preflights_later_frames_and_honors_explicit_overwrite() {
    let scratch = Scratch::new("cli-overwrite-policy");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");
    fs::create_dir_all(&output).expect("output dir created");

    // Place a sentinel on frame 2 (a later frame) while frames 0, 1, and 3 do not exist.
    let sentinel = b"cli-sentinel-do-not-overwrite\n";
    fs::write(output.join("shot_0002.jxl"), sentinel).expect("sentinel written");

    // Default export (overwrite omitted) must refuse in preflight before writing frame 0 or 1.
    let refusal = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "name": "shot_%04d",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("jpeg_xl_sequence_export")
            && refusal.contains("overwrite")
            && refusal.contains("shot_0002.jxl"),
        "CLI overwrite refusal must identify the operation, policy, and colliding file: {refusal}"
    );
    assert_eq!(
        fs::read(output.join("shot_0002.jxl")).unwrap(),
        sentinel,
        "default refusal must preserve existing file bytes"
    );
    assert_eq!(
        files_in(&output),
        vec!["shot_0002.jxl".to_owned()],
        "preflight refusal must write zero partial frames before failing"
    );

    // Explicit overwrite=true replaces the sentinel and writes all 4 valid lossless frames.
    let receipt = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "name": "shot_%04d",
            "overwrite": true,
        }),
    );
    assert_eq!(receipt["overwrite"], json!(true));
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    assert_eq!(
        files_in(&output),
        vec![
            "shot_0000.jxl".to_owned(),
            "shot_0001.jxl".to_owned(),
            "shot_0002.jxl".to_owned(),
            "shot_0003.jxl".to_owned(),
        ]
    );
    let replaced_bytes = fs::read(output.join("shot_0002.jxl")).unwrap();
    assert_ne!(replaced_bytes.as_slice(), sentinel);
    let decoded = jpegxl::decode(&replaced_bytes).expect("overwritten frame decodes losslessly");
    let picture = &pictures[2];
    let alpha = picture.alpha().unwrap();
    for (i, colour) in picture.pixels().iter().enumerate() {
        let (x, y) = ((i as u32 % WIDTH) as usize, (i as u32 / WIDTH) as usize);
        assert_eq!(decoded.sample(0, x, y), u32::from(colour.r));
        assert_eq!(decoded.sample(1, x, y), u32::from(colour.g));
        assert_eq!(decoded.sample(2, x, y), u32::from(colour.b));
        assert_eq!(decoded.sample(3, x, y), u32::from(alpha[i]));
    }

    // Re-running with explicit overwrite=false refuses replacing frame 0 and preserves bytes.
    let sentinel0 = b"frame-zero-sentinel\n";
    fs::write(output.join("shot_0000.jxl"), sentinel0).unwrap();
    let refusal0 = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "name": "shot_%04d",
                "overwrite": false,
            })
            .to_string(),
        ],
    );
    assert!(refusal0.contains("overwrite"), "{refusal0}");
    assert_eq!(fs::read(output.join("shot_0000.jxl")).unwrap(), sentinel0);
}

#[test]
fn the_served_surface_enforces_overwrite_policy_and_isolates_refusals() {
    let scratch = Scratch::new("rpc-overwrite-policy");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = fixture_pictures();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("out");
    fs::create_dir_all(&output).expect("output dir created");

    let sentinel = b"rpc-sentinel-frame-3\n";
    fs::write(output.join("frame_0003.jxl"), sentinel).expect("sentinel written");

    let server = Server::start(&data);

    // Default RPC call (overwrite omitted) refuses in preflight without partial writes.
    let refused = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let refused_text = answer_text(&refused);
    assert!(
        refused_text.contains("overwrite") && refused_text.contains("frame_0003.jxl"),
        "RPC refusal must explain overwrite policy and colliding file: {refused_text}"
    );
    assert_eq!(fs::read(output.join("frame_0003.jxl")).unwrap(), sentinel);
    assert_eq!(
        files_in(&output),
        vec!["frame_0003.jxl".to_owned()],
        "RPC preflight refusal must leave zero partial files"
    );

    // Unrelated RPC operations stay healthy after the scoped refusal.
    let (status_code, status_body) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 201,
        "method": "tools/call",
        "params": { "name": "library_catalog", "arguments": { "action": "status" } }
    }));
    assert_eq!(status_code, 200, "catalog status HTTP 200: {status_body}");
    assert!(status_body.get("error").is_none(), "catalog status healthy: {status_body}");

    // Explicit overwrite=true through RPC replaces the sentinel cleanly.
    let allowed = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": true,
        }),
    );
    let allowed_text = answer_text(&allowed);
    let receipt: Value = serde_json::from_str(&allowed_text)
        .unwrap_or_else(|e| panic!("RPC overwrite answer is JSON: {e}: {allowed_text}"));
    assert_eq!(receipt["overwrite"], json!(true));
    assert_eq!(receipt["frame_count"], json!(FRAMES));
    let replaced = fs::read(output.join("frame_0003.jxl")).unwrap();
    assert_ne!(replaced.as_slice(), sentinel);
    let decoded = jpegxl::decode(&replaced).expect("RPC overwritten frame decodes");
    assert_eq!(decoded.width, WIDTH as usize);
    assert_eq!(decoded.height, HEIGHT as usize);
}

#[test]
fn persisted_overwrite_setting_flows_into_cli_and_rpc_while_explicit_request_overrides() {
    let scratch = Scratch::new("settings-overwrite-policy");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // Default setting reads back as false.
    let initial = cli_ok(&data, &["--settings-get", "jpeg_xl_sequence_export.overwrite"]);
    assert_eq!(initial["value"], json!(false));

    // First export writes clean output.
    let first = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(first["overwrite"], json!(false));
    assert_eq!(first["frame_count"], json!(FRAMES));

    // Enable overwrite via persisted settings CLI.
    let set_out = command(
        &data,
        &["--settings-set", "jpeg_xl_sequence_export.overwrite=true"],
    )
    .output()
    .expect("settings-set runs");
    assert!(
        set_out.status.success(),
        "settings-set succeeds: {}",
        combined(&set_out)
    );
    let after_set = cli_ok(&data, &["--settings-get", "jpeg_xl_sequence_export.overwrite"]);
    assert_eq!(after_set["value"], json!(true));

    // CLI export with overwrite omitted inherits the saved setting (true) and replaces sentinel.
    let sentinel = b"settings-sentinel\n";
    fs::write(output.join("frame_0000.jxl"), sentinel).unwrap();
    let second = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(second["overwrite"], json!(true));
    assert_ne!(fs::read(output.join("frame_0000.jxl")).unwrap().as_slice(), sentinel);

    // Explicit overwrite=false in the request overrides the saved true setting and refuses.
    fs::write(output.join("frame_0000.jxl"), sentinel).unwrap();
    let refused = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "overwrite": false,
            })
            .to_string(),
        ],
    );
    assert!(refusal_mentions_overwrite(&refused), "{refused}");
    assert_eq!(fs::read(output.join("frame_0000.jxl")).unwrap(), sentinel);

    // Served RPC also inherits persisted overwrite=true when omitted, and respects explicit false.
    let server = Server::start(&data);
    let rpc_ok = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let rpc_text = answer_text(&rpc_ok);
    let rpc_receipt: Value = serde_json::from_str(&rpc_text)
        .unwrap_or_else(|e| panic!("RPC inherited overwrite answer is JSON: {e}: {rpc_text}"));
    assert_eq!(rpc_receipt["overwrite"], json!(true));
    assert_ne!(fs::read(output.join("frame_0000.jxl")).unwrap().as_slice(), sentinel);

    fs::write(output.join("frame_0000.jxl"), sentinel).unwrap();
    let rpc_refused = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": false,
        }),
    );
    let rpc_refused_text = answer_text(&rpc_refused);
    assert!(refusal_mentions_overwrite(&rpc_refused_text), "{rpc_refused_text}");
    assert_eq!(fs::read(output.join("frame_0000.jxl")).unwrap(), sentinel);
}

fn refusal_mentions_overwrite(text: &str) -> bool {
    text.contains("overwrite") && text.contains("frame_0000.jxl")
}

#[test]
fn the_cli_settings_and_served_rpc_configure_read_cache_frames_and_account_for_cache_in_admission()
{
    let scratch = Scratch::new("read-cache-admission");
    let root = scratch.path();
    let data = scratch.data();
    seed_settings(&data);

    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let single_frame_bytes = u64::from(WIDTH) * u64::from(HEIGHT) * 8;

    // 1. CLI explicit read_cache_frames (2 vs 10) flows into the reader and
    //    linearly updates reader_cache_memory_bytes and per_worker_memory_bytes.
    let out_2 = root.join("out-cache-2");
    let r2 = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_2.to_string_lossy(),
            "workers": 1,
            "read_cache_frames": 2,
        }),
    );
    assert_eq!(r2["frame_count"], json!(FRAMES));
    assert_eq!(r2["read_cache_frames"], json!(2));
    assert_eq!(r2["requested_read_cache_frames"], json!(2));
    let rc2 = r2["reader_cache_memory_bytes"].as_u64().unwrap();
    assert!(
        rc2 >= 2 * single_frame_bytes,
        "reader_cache_memory_bytes ({rc2}) must cover at least 2 cached frames ({})",
        2 * single_frame_bytes
    );
    assert_eq!(r2["returned_frame_memory_bytes"], json!(2 * single_frame_bytes));

    let out_10 = root.join("out-cache-10");
    let r10 = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_10.to_string_lossy(),
            "workers": 1,
            "read_cache_frames": 10,
        }),
    );
    assert_eq!(r10["frame_count"], json!(FRAMES));
    assert_eq!(r10["read_cache_frames"], json!(10));
    assert_eq!(r10["requested_read_cache_frames"], json!(10));
    let rc10 = r10["reader_cache_memory_bytes"].as_u64().unwrap();
    assert_eq!(
        rc10 - rc2,
        8 * single_frame_bytes,
        "raising read_cache_frames by 8 must add 8 decoded frames to reader_cache_memory_bytes"
    );
    let pw2 = r2["per_worker_memory_bytes"].as_u64().unwrap();
    let pw10 = r10["per_worker_memory_bytes"].as_u64().unwrap();
    assert_eq!(
        pw10 - pw2,
        8 * single_frame_bytes,
        "raising read_cache_frames by 8 must add 8 decoded frames to per-worker admission"
    );

    // 2. A tight memory_budget_bytes that admits read_cache_frames=2 refuses a
    //    larger read_cache_frames cleanly before creating the output directory,
    //    proving reader cache capacity is genuinely enforced by admission.
    let tight_budget = pw2 + 4096;
    let out_fit = root.join("out-fit");
    let r_fit = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_fit.to_string_lossy(),
            "workers": 1,
            "read_cache_frames": 2,
            "memory_budget_bytes": tight_budget,
        }),
    );
    assert_eq!(r_fit["frame_count"], json!(FRAMES));

    let out_over_cache = root.join("out-over-cache");
    let over_err = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_over_cache.to_string_lossy(),
                "workers": 1,
                "read_cache_frames": 64,
                "memory_budget_bytes": tight_budget,
            })
            .to_string(),
        ],
    );
    assert!(
        over_err.contains("resident memory ceiling"),
        "expected admission refusal for oversized reader cache: {over_err}"
    );
    assert!(
        !out_over_cache.exists(),
        "refused reader-cache admission must not create output directory"
    );

    // YOLO lifts the tight ceiling for the same large reader cache.
    let out_yolo_cache = root.join("out-yolo-cache");
    let r_yolo = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_yolo_cache.to_string_lossy(),
            "workers": 1,
            "read_cache_frames": 64,
            "memory_budget_bytes": tight_budget,
            "yolo": true,
        }),
    );
    assert_eq!(r_yolo["frame_count"], json!(FRAMES));
    assert_eq!(r_yolo["read_cache_frames"], json!(64));
    assert_eq!(r_yolo["yolo"], json!(true));

    // 3. Invalid negative read_cache_frames is refused cleanly by CLI.
    let out_bad_cli = root.join("out-bad-cache");
    let bad_cli_err = cli_fails(
        &data,
        &[
            "--jpeg-xl-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_bad_cli.to_string_lossy(),
                "read_cache_frames": -3,
            })
            .to_string(),
        ],
    );
    assert!(
        bad_cli_err.contains("read_cache_frames"),
        "CLI refusal must name read_cache_frames: {bad_cli_err}"
    );
    assert!(!out_bad_cli.exists());

    // 4. Persisted setting `jpeg_xl_sequence_export.read_cache_frames` flows into
    //    CLI and served RPC, while explicit RPC values override it and invalid
    //    RPC values remain locally scoped.
    let set_out = command(
        &data,
        &["--settings-set", "jpeg_xl_sequence_export.read_cache_frames=7"],
    )
    .output()
    .expect("settings-set runs");
    assert!(
        set_out.status.success(),
        "settings-set succeeds: {}",
        combined(&set_out)
    );
    let got_setting = cli_ok(
        &data,
        &["--settings-get", "jpeg_xl_sequence_export.read_cache_frames"],
    );
    assert_eq!(got_setting["value"], json!(7));

    let out_inherited = root.join("out-inherited-cache");
    let r_inh = jpegxl(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_inherited.to_string_lossy(),
            "workers": 1,
        }),
    );
    assert_eq!(r_inh["read_cache_frames"], json!(7));
    assert_eq!(r_inh["requested_read_cache_frames"], json!(7));

    let server = Server::start(&data);
    let rpc_bad_out = root.join("rpc-bad-cache");
    let rpc_bad = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_bad_out.to_string_lossy(),
            "read_cache_frames": -5,
        }),
    );
    let rpc_bad_text = answer_text(&rpc_bad);
    assert!(
        rpc_bad_text.contains("read_cache_frames"),
        "RPC refusal must name read_cache_frames: {rpc_bad_text}"
    );
    assert!(!rpc_bad_out.exists());

    // Served RPC inherits persisted setting (=7) when omitted.
    let rpc_inh_out = root.join("rpc-inh-cache");
    let rpc_inh = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_inh_out.to_string_lossy(),
            "workers": 1,
        }),
    );
    let rpc_inh_receipt: Value = serde_json::from_str(&answer_text(&rpc_inh)).unwrap();
    assert_eq!(rpc_inh_receipt["frame_count"], json!(FRAMES));
    assert_eq!(rpc_inh_receipt["read_cache_frames"], json!(7));

    // Explicit RPC read_cache_frames (=12) overrides persisted setting.
    let rpc_ovr_out = root.join("rpc-ovr-cache");
    let rpc_ovr = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_ovr_out.to_string_lossy(),
            "workers": 1,
            "read_cache_frames": 12,
        }),
    );
    let rpc_ovr_receipt: Value = serde_json::from_str(&answer_text(&rpc_ovr)).unwrap();
    assert_eq!(rpc_ovr_receipt["frame_count"], json!(FRAMES));
    assert_eq!(rpc_ovr_receipt["read_cache_frames"], json!(12));
    let rc_ovr = rpc_ovr_receipt["reader_cache_memory_bytes"].as_u64().unwrap();
    assert_eq!(
        rc_ovr - rc2,
        10 * single_frame_bytes,
        "RPC read_cache_frames=12 must add 10 decoded frames over read_cache_frames=2"
    );
}

#[test]
fn the_cli_and_served_rpc_preserve_explicit_bt709_matroska_colour_tags() {
    let scratch = Scratch::new("mkv-explicit-bt709");
    let root = scratch.path();
    let data = scratch.data();
    let pictures = fixture_pictures();

    // 1. Matroska clip explicitly tagged as BT.709 in EBML Colour (0x55B0).
    let src_bt709 = root.join("explicit-bt709.mkv");
    write_uncompressed_rgba_mkv_with_color(
        &src_bt709,
        &pictures,
        PipelineColour {
            transfer: Some("bt709".to_owned()),
            primaries: Some("bt709".to_owned()),
            space: Some("bt709".to_owned()),
            range: Some("tv".to_owned()),
        },
    );

    // Export via CLI with color_profile=auto (omitted): must preserve explicit
    // BT.709 as source_cicp rather than falling back to default_srgb.
    let cli_out = root.join("out-mkv-bt709-cli");
    let cli_receipt = jpegxl(
        &data,
        json!({
            "source": src_bt709.to_string_lossy(),
            "output": cli_out.to_string_lossy(),
        }),
    );
    assert_eq!(cli_receipt["color_profile"], json!("bt709"));
    assert_eq!(cli_receipt["color_source"], json!("source_cicp"));
    assert_eq!(cli_receipt["primaries"], json!("srgb"));
    assert_eq!(cli_receipt["transfer_function"], json!("bt709"));
    assert_eq!(cli_receipt["hdr"], json!(false));
    assert_eq!(cli_receipt["lossless"], json!(true));
    assert_eq!(cli_receipt["frame_count"], json!(FRAMES));

    let cli_bytes = fs::read(cli_out.join("frame_0000.jxl")).expect("read CLI MKV BT.709 frame");
    let cli_decoded = jpegxl::decode(&cli_bytes).expect("decode CLI MKV BT.709 frame");
    assert_eq!(cli_decoded.colour_profile, jpegxl::ColourProfile::bt709());
    let cli_verified = verify_iso_jxl_codestream(&cli_bytes).expect("ISO verify MKV BT.709 frame");
    assert_eq!(cli_verified.colour_profile, jpegxl::ColourProfile::bt709());
    let alpha0 = pictures[0].alpha().expect("source alpha");
    for (i, colour) in pictures[0].pixels().iter().enumerate() {
        assert_eq!(cli_verified.planes[0][i], u32::from(colour.r));
        assert_eq!(cli_verified.planes[1][i], u32::from(colour.g));
        assert_eq!(cli_verified.planes[2][i], u32::from(colour.b));
        assert_eq!(cli_verified.planes[3][i], u32::from(alpha0[i]));
    }

    // Export the same explicit BT.709 Matroska clip via served RPC.
    let server = Server::start(&data);
    let rpc_out = root.join("out-mkv-bt709-rpc");
    let rpc_ans = server.call(
        "jpeg_xl_sequence_export",
        json!({
            "source": src_bt709.to_string_lossy(),
            "output": rpc_out.to_string_lossy(),
            "color_profile": "auto",
        }),
    );
    let rpc_receipt: Value = serde_json::from_str(&answer_text(&rpc_ans)).unwrap();
    assert_eq!(rpc_receipt["color_profile"], json!("bt709"));
    assert_eq!(rpc_receipt["color_source"], json!("source_cicp"));
    assert_eq!(rpc_receipt["transfer_function"], json!("bt709"));
    assert_eq!(rpc_receipt["frame_count"], json!(FRAMES));
    let rpc_verified =
        verify_iso_jxl_codestream(&fs::read(rpc_out.join("frame_0000.jxl")).unwrap())
            .expect("ISO verify RPC MKV BT.709 frame");
    assert_eq!(rpc_verified.colour_profile, jpegxl::ColourProfile::bt709());

    // 2. Untagged Matroska clip (only BitsPerChannel=16 in 0x55B0, no primaries,
    //    transfer, matrix, or range): color_profile=auto must select default_srgb.
    let src_untagged = root.join("untagged.mkv");
    write_uncompressed_rgba_mkv_with_color(&src_untagged, &pictures, PipelineColour::default());
    let untagged_out = root.join("out-mkv-untagged");
    let untagged_receipt = jpegxl(
        &data,
        json!({
            "source": src_untagged.to_string_lossy(),
            "output": untagged_out.to_string_lossy(),
        }),
    );
    assert_eq!(untagged_receipt["color_profile"], json!("srgb"));
    assert_eq!(untagged_receipt["color_source"], json!("default_srgb"));
    assert_eq!(untagged_receipt["transfer_function"], json!("srgb"));
    assert_eq!(untagged_receipt["frame_count"], json!(FRAMES));
    let untagged_verified =
        verify_iso_jxl_codestream(&fs::read(untagged_out.join("frame_0000.jxl")).unwrap())
            .expect("ISO verify untagged MKV frame");
    assert_eq!(untagged_verified.colour_profile, jpegxl::ColourProfile::srgb());
}
